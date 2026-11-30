/* The run engine's Python boundary: Value <-> Python conversion, NodeError/Aborted <-> Python exceptions, and the
 * test entries run_native and native_schema_ids (native/tests/native_differential.py). */
#include "engine.hpp"
#include "numpy_pool.hpp"

#include <pybind11/gil_safe_call_once.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <variant>

namespace py = pybind11;

namespace cn::run {
namespace {

constexpr const char *image_capsule = "chainner_c.run.image";

/* The Python names the conversion uses, imported at the first conversion. */
struct Names {
    py::object path, path_type, enumeration, color, seed, lazy, aborted, generator, require, ndarray_type;
};

const Names &names()
{
    PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<Names> storage;
    return storage
        .call_once_and_store_result([] {
            py::module_ pathlib = py::module_::import("pathlib");
            py::module_ api = py::module_::import("api");
            py::module_ numpy = py::module_::import("numpy");
            return Names{pathlib.attr("Path"),
                         py::type::of(pathlib.attr("Path")()),
                         py::module_::import("enum").attr("Enum"),
                         py::module_::import("nodes.impl.color.color").attr("Color"),
                         py::module_::import("nodes.utils.seed").attr("Seed"),
                         api.attr("Lazy"),
                         api.attr("Aborted"),
                         api.attr("Generator"),
                         numpy.attr("require"),
                         numpy.attr("ndarray")};
        })
        .get_stored();
}

bool is_instance(py::handle object, const py::object &type)
{
    int result = PyObject_IsInstance(object.ptr(), type.ptr());
    if (result < 0) throw py::error_already_set();
    return result != 0;
}

void release_capsule(PyObject *capsule)
{
    delete static_cast<std::shared_ptr<const ImageStorage> *>(PyCapsule_GetPointer(capsule, image_capsule));
}

/* The engine storage an array views (its base is an engine image capsule); null for any other array. */
std::shared_ptr<const ImageStorage> engine_storage(const py::array &array)
{
    py::object base = array.base();
    if (!base || !PyCapsule_IsValid(base.ptr(), image_capsule)) return nullptr;
    return *static_cast<std::shared_ptr<const ImageStorage> *>(PyCapsule_GetPointer(base.ptr(), image_capsule));
}

/* An array's image shape; a TypeError for anything the engine's Image cannot hold. */
struct Shape {
    int32_t height, width, channels;
};

Shape image_shape(const py::array &array)
{
    py::ssize_t channels = array.ndim() == 3 ? array.shape(2) : 1;
    if ((array.ndim() != 2 && array.ndim() != 3) || (channels != 1 && channels != 3 && channels != 4) ||
        array.shape(0) > std::numeric_limits<int32_t>::max() || array.shape(1) > std::numeric_limits<int32_t>::max())
        throw py::type_error(py::str("The native engine takes images of 1, 3 or 4 channels, not an array of shape {}")
                                 .format(array.attr("shape")));
    return {int32_t(array.shape(0)), int32_t(array.shape(1)), int32_t(channels)};
}

Image borrow(const py::array &array, const Shape &shape)
{
    auto *data = static_cast<float *>(const_cast<void *>(array.data()));
    std::shared_ptr<const ImageStorage> storage = engine_storage(array);
    if (!storage) storage = std::make_shared<ImageStorage>(data, py_ref(array));
    return Image{std::move(storage), data, shape.height, shape.width, shape.channels};
}

/* array itself when it is C-contiguous and aligned, else the copy np.require(array, None, "CA") makes (as
 * native.f32 does), with its dtype and bits, read-only: only the engine holds it. */
py::array c_aligned(const py::array &array)
{
    if ((array.flags() & py::array::c_style) && (array.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_)) return array;
    py::array copy = names().require(array, py::none(), "CA");
    copy.attr("setflags")(py::arg("write") = false);
    return copy;
}

Image image_from_array(const py::array &array)
{
    Shape shape = image_shape(array);
    if (!py::isinstance<py::array_t<float>>(array))
        throw py::type_error(py::str("An enforced image is float32, not {}").format(array.dtype()));
    return borrow(c_aligned(array), shape);
}

/* The whole of a borrowed array: that array itself. */
bool whole(py::handle owner, const Image &image)
{
    if (!py::isinstance<py::array>(owner)) return false;
    auto array = py::reinterpret_borrow<py::array>(owner);
    return array.data() == image.data && array.shape(0) == image.height && array.shape(1) == image.width &&
           array.size() == py::ssize_t(image.values());
}

py::object image_to_python(const Image &image)
{
    if (const PyRef &owner = image.storage->owner(); owner.handle) {
        py::handle object(static_cast<PyObject *>(owner.handle.get()));
        if (whole(object, image)) return py::reinterpret_borrow<py::object>(object);
    }
    std::vector<py::ssize_t> shape{image.height, image.width};
    std::vector<py::ssize_t> strides{py::ssize_t(sizeof(float)) * image.width * image.channels,
                                     py::ssize_t(sizeof(float)) * image.channels};
    if (image.channels != 1) {
        shape.push_back(image.channels);
        strides.push_back(sizeof(float));
    }
    py::array array;
    if (image.values() == 0) {
        array = py::array_t<float>(shape);
    } else {
        auto *kept = new std::shared_ptr<const ImageStorage>(image.storage);
        PyObject *capsule = PyCapsule_New(kept, image_capsule, release_capsule);
        if (!capsule) {
            delete kept;
            throw py::error_already_set();
        }
        array = py::array(py::dtype::of<float>(), shape, strides, image.data, py::reinterpret_steal<py::object>(capsule));
    }
    array.attr("setflags")(py::arg("write") = false);
    return array;
}

/* A LazyValue reading an api.Lazy (with the GIL, once). */
class PythonLazy final : public LazyValue {
public:
    explicit PythonLazy(PyRef lazy) : lazy_(std::move(lazy)) {}

    const Value &value() override
    {
        std::call_once(once_, [this] {
            py::gil_scoped_acquire held;
            try {
                try {
                    value_ = to_value(py::handle(object()).attr("value"));
                } catch (py::error_already_set &error) {
                    rethrow_python_error(error);
                }
            } catch (...) {
                error_ = std::current_exception();
            }
        });
        if (error_) std::rethrow_exception(error_);
        return value_;
    }

    PyObject *object() const noexcept { return static_cast<PyObject *>(lazy_.handle.get()); }

private:
    PyRef lazy_;
    std::once_flag once_;
    Value value_;
    std::exception_ptr error_;
};

py::object lazy_to_python(const std::shared_ptr<LazyValue> &lazy)
{
    if (auto *python = dynamic_cast<PythonLazy *>(lazy.get())) return py::reinterpret_borrow<py::object>(python->object());
    return names().lazy(py::cpp_function([lazy]() {
        const Value *value;
        {
            py::gil_scoped_release unlocked;
            value = &lazy->value();
        }
        return to_python(*value);
    }));
}

py::object exception_type(const std::string &name)
{
    size_t dot = name.rfind('.');
    py::object type = dot == std::string::npos
                          ? py::module_::import("builtins").attr(name.c_str())
                          : py::module_::import(name.substr(0, dot).c_str()).attr(name.substr(dot + 1).c_str());
    if (!PyType_Check(type.ptr()) || !PyType_IsSubtype(reinterpret_cast<PyTypeObject *>(type.ptr()),
                                                       reinterpret_cast<PyTypeObject *>(PyExc_Exception)))
        throw py::type_error("Not an exception type: " + name);
    return type;
}

/* python_exception (engine.hpp). */
py::object exception_object(const NodeError &error)
{
    if (error.exception.handle) return py::reinterpret_borrow<py::object>(static_cast<PyObject *>(error.exception.handle.get()));
    try {
        return exception_type(error.python_type)(py::str(error.message));
    } catch (py::error_already_set &) {
    } catch (const py::type_error &) {
    }
    return py::reinterpret_borrow<py::object>(PyExc_RuntimeError)(py::str(error.python_type + ": " + error.message));
}

/* A generator item's iterated outputs as its supplier yields them: one value, or a tuple of several. */
py::object item_to_python(const std::vector<Value> &item)
{
    if (item.size() == 1) return to_python(item[0]);
    py::tuple values(item.size());
    for (size_t i = 0; i < item.size(); ++i) values[i] = to_python(item[i]);
    return values;
}

/* A NodeError as the Python exception it names; Aborted as api's Aborted. */
void translate(std::exception_ptr pending)
{
    try {
        std::rethrow_exception(pending);
    } catch (const NodeError &error) {
        py::object exception = exception_object(error);
        PyErr_SetObject(reinterpret_cast<PyObject *>(Py_TYPE(exception.ptr())), exception.ptr());
    } catch (const Aborted &) {
        PyErr_SetNone(names().aborted.ptr());
    }
}

/* run_native's context: never aborted; the given node id, storage directory and package settings. */
class RunContext final : public NodeContext {
public:
    RunContext(std::map<std::string, Value, std::less<>> settings, std::string node_id, std::filesystem::path storage_dir)
        : settings_(std::move(settings)), node_id_(std::move(node_id)), storage_dir_(std::move(storage_dir))
    {
    }
    bool aborted() const noexcept override { return false; }
    void check_aborted() const override {}
    std::string_view node_id() const noexcept override { return node_id_; }
    const std::filesystem::path &storage_dir() const noexcept override { return storage_dir_; }
    const Value *setting(std::string_view key) const noexcept override
    {
        auto found = settings_.find(key);
        return found == settings_.end() ? nullptr : &found->second;
    }

private:
    std::map<std::string, Value, std::less<>> settings_;
    std::string node_id_;
    std::filesystem::path storage_dir_;
};

/* A native generator's items, as the iterable its Generator's supplier returns: each next() describes and
 * materializes one item with the GIL released; an item's NodeError is yielded as its exception (an item error, as
 * Generator.from_list yields them). It keeps the context and inputs the source was created with. */
class NativeItems {
public:
    NativeItems(std::shared_ptr<RunContext> context, std::vector<Value> inputs, std::unique_ptr<ItemSource> source)
        : context_(std::move(context)), inputs_(std::move(inputs)), source_(std::move(source))
    {
    }

    py::object next()
    {
        std::vector<Value> item;
        std::exception_ptr failure;
        bool more;
        {
            py::gil_scoped_release unlocked;
            int64_t token = 0;
            more = source_->describe(token);
            if (more) {
                try {
                    source_->materialize(token, item);
                } catch (const NodeError &) {
                    failure = std::current_exception();
                } catch (const RunPython &) {
                    failure = std::make_exception_ptr(materialize_handed_back());
                } catch (const std::bad_variant_access &) {
                    failure = std::make_exception_ptr(materialize_handed_back());
                }
            }
        }
        if (!more) throw py::stop_iteration();
        if (failure) {
            try {
                std::rethrow_exception(failure);
            } catch (const NodeError &error) {
                return exception_object(error);
            }
        }
        return item_to_python(item);
    }

    const ItemSource &source() const noexcept { return *source_; }

private:
    std::shared_ptr<RunContext> context_;
    std::vector<Value> inputs_;
    std::unique_ptr<ItemSource> source_;
};

/* An api.Generator over a native item source: expected_length, fail_fast and source_paths from the source; its
 * supplier returns the items once (the executor calls it once per run). */
py::object native_generator(const std::shared_ptr<NativeItems> &items)
{
    const ItemSource &source = items->source();
    std::vector<std::filesystem::path> paths;
    py::object source_paths = py::none();
    if (source.source_paths(paths)) {
        py::tuple tuple(paths.size());
        for (size_t i = 0; i < paths.size(); ++i) tuple[i] = to_python(Path{paths[i]});
        source_paths = tuple;
    }
    auto pending = std::make_shared<std::shared_ptr<NativeItems>>(items);
    py::cpp_function supplier([pending]() -> py::object {
        if (!*pending) throw py::value_error("A native generator's items can be read once");
        py::object iterable = py::cast(*pending);
        pending->reset();
        return iterable;
    });
    return names().generator(supplier, source.expected_length(), source.fail_fast(), py::none(), source_paths);
}

/* _chainner_graph.NativeDeclined, set when the module is bound. */
PyObject *native_declined = nullptr;

/* Runs a node's native entry point on enforced inputs. A regular node returns its outputs; a generator returns
 * [api.Generator over its items, *static outputs]. An entry point that declines to Python (RunPython, or an input
 * of a type it does not take: std::bad_variant_access, as the executor treats it) raises NativeDeclined. */
py::list run_native(const std::string &schema_id, const py::list &inputs, const py::object &settings,
                    const std::string &node_id, const py::object &storage_dir)
{
    const Entry *entry = find_entry(schema_id);
    if (!entry) throw py::key_error("No native entry point for " + schema_id);
    std::vector<Value> values;
    values.reserve(inputs.size());
    for (py::handle input : inputs) values.push_back(to_value(input));
    std::map<std::string, Value, std::less<>> parsed;
    if (!settings.is_none()) {
        if (!py::isinstance<py::dict>(settings))
            throw py::type_error(
                py::str("settings must be a dict, not {}").format(py::type::of(settings).attr("__name__")));
        for (auto [key, value] : py::reinterpret_borrow<py::dict>(settings))
            parsed.emplace(py::str(key), to_value(value));
    }
    std::filesystem::path directory;
    if (!storage_dir.is_none()) {
        Value path = to_value(storage_dir);
        if (!std::holds_alternative<Path>(path))
            throw py::type_error(
                py::str("storage_dir must be a pathlib.Path, not {}").format(py::type::of(storage_dir).attr("__name__")));
        directory = std::get<Path>(path).value;
    }
    auto context = std::make_shared<RunContext>(std::move(parsed), node_id, std::move(directory));
    std::vector<Value> outputs;
    py::list result;
    std::unique_ptr<ItemSource> source;
    try {
        py::gil_scoped_release unlocked;
        if (entry->run)
            entry->run(*context, values, outputs);
        else
            source = entry->generator(*context, values, outputs);
    } catch (const RunPython &) {
        PyErr_SetString(native_declined, schema_id.c_str());
        throw py::error_already_set();
    } catch (const std::bad_variant_access &) {
        // An input of a type the entry point does not take: the executor runs the body (Run::run_native).
        PyErr_SetString(native_declined, schema_id.c_str());
        throw py::error_already_set();
    }
    if (!entry->run) {
        if (!source) throw py::value_error(schema_id + " returned no item source");
        result.append(native_generator(std::make_shared<NativeItems>(context, std::move(values), std::move(source))));
    }
    for (const Value &output : outputs) result.append(to_python(output));
    return result;
}

py::list native_schema_ids()
{
    py::list ids;
    for (const auto &[id, entry] : entries()) ids.append(id);
    return ids;
}

/* Trusted internal backing-bounds query for immutable views over truly engine-owned pooled ImageStorage.
 * Returns (root_address, billed_bytes) only when `object` is an exact read-only native float32 NumPy array whose
 * `.base` chain consists of exact read-only non-object ndarrays ending at `engine_storage` with pooled storage
 * (`!owner && bytes() > 0`) and whose elements lie strictly within `[root, root + storage->bytes())`.
 * `billed_bytes` is `max(storage->bytes(), cn_numpy_pool_live_capacity(storage->data()))` so reused oversized pool
 * blocks are billed at actual committed capacity while pixel bounds remain strictly within `ImageStorage::bytes()`.
 * Returns None for borrowed Python storage, writable arrays, subclasses, or any unverified/out-of-bounds view. */
py::object engine_image_backing(py::handle object)
{
    const auto *ndarray_type = reinterpret_cast<PyTypeObject *>(names().ndarray_type.ptr());
    auto is_exact_ndarray = [ndarray_type](py::handle h) noexcept { return Py_TYPE(h.ptr()) == ndarray_type; };

    if (!is_exact_ndarray(object)) return py::none();
    py::array arr = py::reinterpret_borrow<py::array>(object);
    if (arr.writeable()) return py::none();

    constexpr char native_order = std::endian::native == std::endian::little ? '<' : '>';
    const py::dtype dt = arr.dtype();
    const char order = dt.byteorder();
    if (dt.has_fields() || dt.kind() != 'f' || dt.itemsize() != py::ssize_t(sizeof(float)) ||
        (order != '=' && order != '|' && order != native_order))
        return py::none();

    std::shared_ptr<const ImageStorage> storage;
    py::object current = py::reinterpret_borrow<py::object>(object);
    std::vector<const void *> seen;
    seen.reserve(8);
    for (int depth = 0; depth < 32; ++depth) {
        if (!is_exact_ndarray(current)) return py::none();
        if (std::find(seen.begin(), seen.end(), current.ptr()) != seen.end()) return py::none();
        seen.push_back(current.ptr());

        py::array cur_arr = py::reinterpret_borrow<py::array>(current);
        if (cur_arr.writeable()) return py::none();
        const py::dtype cur_dt = cur_arr.dtype();
        if (cur_dt.has_fields() || cur_dt.kind() == 'O') return py::none();

        if (auto found = engine_storage(cur_arr)) {
            storage = std::move(found);
            break;
        }
        py::object base = cur_arr.base();
        if (!base || base.is_none()) return py::none();
        current = std::move(base);
    }

    if (!storage || storage->owner().handle || storage->bytes() == 0 || !storage->data()) return py::none();

    const uintptr_t root_lo = reinterpret_cast<uintptr_t>(storage->data());
    const size_t logical_bytes = storage->bytes();
    if (logical_bytes > std::numeric_limits<uintptr_t>::max() - root_lo) return py::none();
    const uintptr_t logical_hi = root_lo + logical_bytes;

    const py::ssize_t ndim = arr.ndim();
    if (ndim <= 0) return py::none();
    const uintptr_t itemsize = static_cast<uintptr_t>(arr.itemsize());
    const uintptr_t data_addr = reinterpret_cast<uintptr_t>(arr.data());
    if (data_addr < root_lo || data_addr > logical_hi) return py::none();

    uint64_t count = 1;
    uintptr_t min_offset = 0;
    uintptr_t max_offset = 0;
    for (py::ssize_t d = 0; d < ndim; ++d) {
        const py::ssize_t dim = arr.shape(d);
        if (dim <= 0) return py::none();
        const uint64_t udim = static_cast<uint64_t>(dim);
        if (udim > std::numeric_limits<size_t>::max() / count) return py::none();
        count *= udim;

        const uint64_t steps = udim - 1;
        if (steps == 0) continue;
        const py::ssize_t stride = arr.strides(d);
        const uint64_t abs_stride =
            stride < 0 ? static_cast<uint64_t>(-(stride + 1)) + 1u : static_cast<uint64_t>(stride);
        if (abs_stride > std::numeric_limits<uintptr_t>::max() / steps) return py::none();
        const uintptr_t reach = static_cast<uintptr_t>(steps * abs_stride);
        if (stride < 0) {
            if (reach > std::numeric_limits<uintptr_t>::max() - min_offset) return py::none();
            min_offset += reach;
        } else {
            if (reach > std::numeric_limits<uintptr_t>::max() - max_offset) return py::none();
            max_offset += reach;
        }
    }
    if (count > std::numeric_limits<size_t>::max() / itemsize) return py::none();
    if (min_offset > data_addr - root_lo) return py::none();
    if (max_offset > logical_hi - data_addr) return py::none();
    if (itemsize > (logical_hi - data_addr) - max_offset) return py::none();

    const size_t pooled_cap = cn_numpy_pool_live_capacity(storage->data());
    const size_t billed_bytes = std::max(logical_bytes, pooled_cap);
    if (billed_bytes > std::numeric_limits<uintptr_t>::max() - root_lo) return py::none();

    return py::make_tuple(py::int_(root_lo), py::int_(billed_bytes));
}

}  // namespace

namespace {

/* References dropped by threads without the GIL, released in a batch by the next thread that takes it: no GIL
 * is taken only to drop a reference. */
std::mutex deferred_lock;
std::vector<PyObject *> deferred;

}  // namespace

PyRef py_ref(py::handle object)
{
    return PyRef{std::shared_ptr<void>(object.inc_ref().ptr(), [](void *held) {
        if (Py_IsFinalizing()) return;
        if (PyGILState_Check()) {
            Py_DECREF(static_cast<PyObject *>(held));
            return;
        }
        std::lock_guard<std::mutex> locked(deferred_lock);
        deferred.push_back(static_cast<PyObject *>(held));
    })};
}

void release_deferred()
{
    std::vector<PyObject *> pending;
    {
        std::lock_guard<std::mutex> locked(deferred_lock);
        pending.swap(deferred);
    }
    for (PyObject *object : pending) Py_DECREF(object);
}

Value to_value(py::handle object)
{
    if (object.is_none()) return std::monostate{};
    if (PyBool_Check(object.ptr())) return object.ptr() == Py_True;
    const Names &python = names();
    if (is_instance(object, python.enumeration)) return to_value(object.attr("value"));
    // Exact types: a subclass (np.float64, np.str_, an int subclass) stays itself, as its node's body keeps it.
    if (PyLong_CheckExact(object.ptr())) {
        int overflow = 0;
        long long number = PyLong_AsLongLongAndOverflow(object.ptr(), &overflow);
        if (number == -1 && PyErr_Occurred()) throw py::error_already_set();
        if (overflow) return py_ref(object);
        return int64_t(number);
    }
    if (PyFloat_CheckExact(object.ptr())) return PyFloat_AS_DOUBLE(object.ptr());
    if (PyUnicode_CheckExact(object.ptr())) {
        Py_ssize_t size = 0;
        const char *text = PyUnicode_AsUTF8AndSize(object.ptr(), &size);
        if (!text) {
            PyErr_Clear();  // a lone surrogate: kept as the Python string
            return py_ref(object);
        }
        return std::string(text, size_t(size));
    }
    // The platform's concrete path type only (what to_python makes): a pure or foreign path stays itself.
    if (Py_TYPE(object.ptr()) == reinterpret_cast<PyTypeObject *>(python.path_type.ptr())) {
        py::str text(object);
#ifdef _WIN32
        Py_ssize_t size = 0;
        wchar_t *wide = PyUnicode_AsWideCharString(text.ptr(), &size);
        if (!wide) throw py::error_already_set();
        Path path{std::filesystem::path(std::wstring(wide, size_t(size)))};
        PyMem_Free(wide);
        return path;
#else
        // The name's bytes as os.fsencode gives them (the file system encoding, surrogateescape).
        auto bytes = py::reinterpret_steal<py::bytes>(PyUnicode_EncodeFSDefault(text.ptr()));
        if (!bytes) {
            PyErr_Clear();  // a lone surrogate that no escape gives: kept as the Python path
            return py_ref(object);
        }
        return Path{std::filesystem::path(std::string(PyBytes_AS_STRING(bytes.ptr()), size_t(PyBytes_GET_SIZE(bytes.ptr()))))};
#endif
    }
    if (is_instance(object, python.color)) {
        // Channels are floats, or ints where Color's _norm kept one (Color.gray(0)); anything else stays itself.
        Color color;
        bool any_integral = false;
        std::vector<bool> integral;
        for (py::handle channel : object.attr("value")) {
            if (PyFloat_CheckExact(channel.ptr())) {
                color.values.push_back(PyFloat_AS_DOUBLE(channel.ptr()));
                integral.push_back(false);
                continue;
            }
            if (!PyLong_CheckExact(channel.ptr())) return py_ref(object);
            int overflow = 0;
            long long whole = PyLong_AsLongLongAndOverflow(channel.ptr(), &overflow);
            if (whole == -1 && PyErr_Occurred()) throw py::error_already_set();
            // Beyond 2**53 a double would not keep the int exactly
            if (overflow != 0 || whole > (1LL << 53) || whole < -(1LL << 53)) return py_ref(object);
            color.values.push_back(double(whole));
            integral.push_back(true);
            any_integral = true;
        }
        if (any_integral) color.integral = std::move(integral);
        return color;
    }
    if (is_instance(object, python.seed)) {
        int overflow = 0;
        long long seed = PyLong_AsLongLongAndOverflow(object.attr("value").ptr(), &overflow);
        if (seed == -1 && PyErr_Occurred()) throw py::error_already_set();
        if (overflow == 0) return Seed{seed};
        return py_ref(object);  // beyond int64: an entry point declines (RunPython)
    }
    if (py::isinstance<py::array>(object)) return image_from_array(py::reinterpret_borrow<py::array>(object));
    if (is_instance(object, python.lazy)) return std::shared_ptr<LazyValue>(std::make_shared<PythonLazy>(py_ref(object)));
    return py_ref(object);
}

py::object to_python(const Value &value)
{
    return std::visit(
        [](const auto &v) -> py::object {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::monostate>) return py::none();
            else if constexpr (std::is_same_v<T, int64_t>) return py::int_(v);
            else if constexpr (std::is_same_v<T, double>) return py::float_(v);
            else if constexpr (std::is_same_v<T, bool>) return py::bool_(v);
            else if constexpr (std::is_same_v<T, std::string>) return py::str(v);
            else if constexpr (std::is_same_v<T, Path>) {
#ifdef _WIN32
                const std::wstring &native = v.value.native();
                PyObject *text = PyUnicode_FromWideChar(native.c_str(), Py_ssize_t(native.size()));
#else
                // os.fsdecode of the name's bytes.
                const std::string &native = v.value.native();
                PyObject *text = PyUnicode_DecodeFSDefaultAndSize(native.data(), Py_ssize_t(native.size()));
#endif
                if (!text) throw py::error_already_set();
                return names().path(py::reinterpret_steal<py::object>(text));
            } else if constexpr (std::is_same_v<T, Color>) {
                py::tuple channels(v.values.size());
                for (size_t i = 0; i < v.values.size(); ++i) {
                    if (i < v.integral.size() && v.integral[i])
                        channels[i] = py::int_(static_cast<long long>(v.values[i]));
                    else
                        channels[i] = py::float_(v.values[i]);
                }
                return names().color(channels);
            } else if constexpr (std::is_same_v<T, Seed>) return names().seed(py::int_(v.value));
            else if constexpr (std::is_same_v<T, Image>) return image_to_python(v);
            else if constexpr (std::is_same_v<T, PyRef>) return py::reinterpret_borrow<py::object>(static_cast<PyObject *>(v.handle.get()));
            else return lazy_to_python(v);
        },
        value);
}

py::object python_exception(const NodeError &error)
{
    return exception_object(error);
}

NodeError materialize_handed_back()
{
    return NodeError("RuntimeError", "A native item source handed an item back to Python in materialize(), which "
                                     "it must not (run_engine.hpp ItemSource); this is a bug in the node's entry point");
}

NodeError node_error(py::error_already_set &error)
{
    py::object type = error.type();
    std::string module = py::str(type.attr("__module__"));
    std::string name = py::str(type.attr("__qualname__"));
    NodeError failure(module == "builtins" ? name : module + "." + name, py::str(error.value()));
    failure.exception = py_ref(error.value());
    return failure;
}

void rethrow_python_error(py::error_already_set &error)
{
    if (error.matches(names().aborted)) throw Aborted{};
    throw node_error(error);
}

}  // namespace cn::run

void cn_bind_run_engine(py::module_ &module)
{
    py::register_local_exception_translator(cn::run::translate);
    cn::run::native_declined = PyErr_NewExceptionWithDoc(
        "_chainner_graph.NativeDeclined",
        "A native entry point declined to its node's Python body (run_engine.hpp RunPython); the message is the "
        "schema id.",
        nullptr, nullptr);
    if (!cn::run::native_declined) throw py::error_already_set();
    module.add_object("NativeDeclined", py::reinterpret_borrow<py::object>(cn::run::native_declined));
    py::class_<cn::run::NativeItems, std::shared_ptr<cn::run::NativeItems>>(module, "_NativeItems")
        .def("__iter__", [](py::object self) { return self; })
        .def("__next__", &cn::run::NativeItems::next);
    module.def("run_native", &cn::run::run_native, py::arg("schema_id"), py::arg("inputs"), py::kw_only(),
               py::arg("settings") = py::none(), py::arg("node_id") = "", py::arg("storage_dir") = py::none(),
               "Run a node's native entry point on its enforced inputs (the values process.enforce_inputs passes) "
               "with a context of the given package settings (a dict), node id and storage directory (a Path); "
               "returns its outputs before output enforcement, images as read-only float32 arrays. A generator "
               "returns [an api.Generator over its native items, *static outputs].");
    module.def("native_schema_ids", &cn::run::native_schema_ids, "The schema ids with a native entry point, sorted.");
    module.def(
        "engine_image_backing",
        &cn::run::engine_image_backing,
        py::arg("array"),
        "For an immutable plain native float32 NumPy view strictly within truly engine-owned pooled "
        "ImageStorage, returns (root_address, root_bytes) for internal backing accounting; returns None "
        "for borrowed, writable, opaque, or out-of-bounds arrays.");
    module.def(
        "run_engine_value",
        [](py::handle value, bool normalize) {
            cn::run::Value converted = cn::run::to_value(value);
            if (const auto *image = std::get_if<cn::run::Image>(&converted); image && normalize)
                converted = cn::run::normalized_output(*image);
            return cn::run::to_python(converted);
        },
        py::arg("value"), py::arg("normalize") = false,
        "A value through the engine's conversion and back; with normalize, an image is then normalized as the "
        "executor normalizes a native image output (normalized_output, ImageOutput.enforce).");
}
