/* chaiNNer video application policy/state, adapted from its GPL-3.0 sources.
 * FFmpeg codecs/processes, ffmpeg-python's public graph builder, CPython object
 * and pipe interfaces, and NumPy's native zero-copy buffer view remain explicit
 * dependencies. No original Python video algorithm is executed by this unit.
 */
#include "graph_python.hpp"
#include "graph_exception.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <vector>
#include <condition_variable>
#include <memory>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#endif

namespace {
namespace py = pybind11;
using graphpy::O;
using graphpy::truth;
using graphpy::steal;
using graphpy::equal;
O global(const py::dict &g, const char *s) { return g[py::str(s)]; }
O builtin(const char *s) { return graphpy::builtin(s); }
O add(const O&a,const O&b) { return steal(PyNumber_Add(a.ptr(),b.ptr())); }
O sub(const O&a,const O&b) { return steal(PyNumber_Subtract(a.ptr(),b.ptr())); }
O mul(const O&a,const O&b) { return steal(PyNumber_Multiply(a.ptr(),b.ptr())); }
O div(const O&a,const O&b) { return steal(PyNumber_TrueDivide(a.ptr(),b.ptr())); }
O mod(const O&a,const O&b) { return steal(PyNumber_Remainder(a.ptr(),b.ptr())); }
bool cmp(const O&a,const O&b,int op) { return truth(steal(PyObject_RichCompare(a.ptr(),b.ptr(),op))); }
O member(const py::dict&g,const char*t,const char*m) { return global(g,t).attr(m); }
py::dict dict(std::initializer_list<std::pair<const char*,O>> entries) {
    py::dict d; for(const auto&v:entries)d[py::str(v.first)]=v.second; return d;
}
O call(const O&f, const py::tuple&a=py::tuple(), const py::dict&k=py::dict()) {
    return steal(PyObject_Call(f.ptr(),a.ptr(),k.ptr()));
}
O fmt(const char*p,const O&v) { return py::str(p).attr("format")(v); }
[[noreturn]] void fail(PyObject *type,const char*message) { graphpy::raise(type,py::str(message)); }
O function_label(const O&f) {return py::str("{}.{}()").attr("format")(f.attr("__module__"),f.attr("__qualname__"));}
py::dict keyword_mapping(const O&f,const O&mapping) {
    // Python's ** expansion requires a mapping, rather than dict(iterable).
    // Preserve its dict fast path, duplicate-key rejection, and diagnostics.
    if(PyDict_Check(mapping.ptr()) && Py_TYPE(mapping.ptr())->tp_iter==PyDict_Type.tp_iter)
        return py::reinterpret_steal<py::dict>(steal(PyDict_Copy(mapping.ptr())).release());
    O keys;
    try {keys=mapping.attr("keys")();}
    catch(const py::error_already_set&e) {
        if(!e.matches(PyExc_AttributeError))throw;
        graphpy::raise(PyExc_TypeError,py::str("{} argument after ** must be a mapping, not {}").attr("format")(
            function_label(f),py::str(Py_TYPE(mapping.ptr())->tp_name)));
    }
    py::dict result;
    for(py::handle kh:keys) {
        O key=py::reinterpret_borrow<O>(kh);
        if(result.contains(key))graphpy::raise(PyExc_TypeError,py::str("{} got multiple values for keyword argument '{}'").attr("format")(function_label(f),key));
        result[key]=mapping[key];
    }
    return result;
}
py::tuple star_arguments(const O&f,const O&values) {
    if(!Py_TYPE(values.ptr())->tp_iter && !PySequence_Check(values.ptr()))
        graphpy::raise(PyExc_TypeError,py::str("{} argument after * must be an iterable, not {}").attr("format")(
            function_label(f),py::str(Py_TYPE(values.ptr())->tp_name)));
    return py::tuple(values);
}

// True when the CLI reader's autorotation transposes the frames, so they are height x
// width: a display matrix (ffprobe's text form, 9 integers in 16.16) whose rotation, as
// fftools get_rotation derives it from av_display_rotation_get, is a quarter turn.
// The PyAV reader (video.py _upright_filters) inserts the same filters.
bool quarter_turn(const O&stream) {
    for(py::handle sh:stream.attr("get")("side_data_list",py::list())) {
        O text=py::reinterpret_borrow<O>(sh).attr("get")("displaymatrix",py::none());
        if(text.is_none())continue;
        std::vector<double> m;
        for(py::handle line:text.attr("splitlines")()) {
            O parts=py::reinterpret_borrow<O>(line).attr("split")(":");
            if(py::len(parts)!=2)continue;
            for(py::handle v:parts[py::int_(1)].attr("split")())
                m.push_back(builtin("float")(builtin("int")(v)).cast<double>()/65536.0);
        }
        if(m.size()!=9)return false;
        double sx=std::hypot(m[0],m[3]),sy=std::hypot(m[1],m[4]);
        if(sx==0.0||sy==0.0)return false;
        double rotation=-(std::atan2(m[1]/sy,m[0]/sx)*180/std::numbers::pi);
        double theta=-std::round(rotation);
        theta-=360*std::floor(theta/360+0.9/360);
        return std::fabs(theta-90)<1.0||std::fabs(theta-270)<1.0;
    }
    return false;
}

// Players disagree on untagged video, and a matrix tag alone is ignored by some (upstream
// chaiNNer #3053), so a W x H frame's YUV is BT.709 when HD (width >= 1280 or height > 576,
// mpv's guess, which Load Video applies to untagged video) and BT.601 otherwise.
bool high_definition(const O&width,const O&height) {
    return cmp(width,py::int_(1280),Py_GE) || cmp(height,py::int_(576),Py_GT);
}
// Whether ffprobe's answer for `path` depends on files besides it, which its version does
// not show: an AviSynth or VapourSynth script, a concat list, an HLS playlist or a DASH manifest, by the
// format option, the extension, or the header FFmpeg's concat and hls demuxers detect a
// list by. A file that cannot be read is counted in (ffprobe reports why).
bool reads_other_files(const py::dict&g,const O&path,const py::dict&options) {
    if(options.contains("f"))
        for(const char*name: {"avisynth","vapoursynth","concat","hls","dash"})
            if(equal(options["f"],py::str(name)))return true;
    O extension=global(g,"os").attr("path").attr("splitext")(path)[py::int_(1)].attr("lower")();
    for(const char*name: {".avs",".vpy",".ffconcat",".m3u8",".m3u",".hls",".mpd"})
        if(equal(extension,py::str(name)))return true;
    O head;
    try {
        O file=builtin("open")(path,"rb");
        try {head=file.attr("read")(16);}
        catch(...) {file.attr("close")();throw;}
        file.attr("close")();
    } catch(const py::error_already_set&e) {
        if(!e.matches(PyExc_OSError))throw;
        return true;
    }
    return truth(head.attr("startswith")(py::make_tuple(py::bytes("ffconcat version"),py::bytes("#EXTM3U"))));
}
// ffmpeg.probe(path, cmd=ffprobe, **options), kept for the file's version: a file is
// previewed and read many times, and each probe runs ffprobe (25-45 ms). The key is the
// file's version (video.py's file_identity: absolute path, device, index, size, last-write
// time, st_ctime_ns, which is the creation time on Windows, and there also the change
// time), the ffprobe and the options; the 64 newest are kept. A missing file, one whose
// version cannot be read, or one that reads other files (reads_other_files) is probed every
// time, and a failed probe is not kept. Each call returns its own copy, which the caller
// may change. The options cannot name another ffprobe (cmd), which would leave the key's.
O probe_file(const py::dict&g,const O&path,const O&ffprobe,const py::dict&options) {
    if(options.contains("cmd"))
        fail(PyExc_TypeError,"video_probe() got multiple values for keyword argument 'cmd'");
    py::dict arguments;
    arguments["cmd"]=ffprobe;
    for(auto item:options)arguments[item.first]=item.second;
    O key=py::none();
    try {
        O identity=global(g,"file_identity")(global(g,"Path")(path));
        if(!identity[py::int_(1)].is_none() && !reads_other_files(g,path,options))
            key=py::make_tuple(identity,ffprobe,builtin("tuple")(builtin("sorted")(options.attr("items")())));
    } catch(const py::error_already_set&e) {
        if(!e.matches(PyExc_OSError))throw;
    }
    PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::dict> storage;
    py::dict&probes=storage.call_once_and_store_result([]{return py::dict();}).get_stored();
    O deepcopy=py::module_::import("copy").attr("deepcopy");
    if(!key.is_none()) {
        // One lookup: another thread may evict the entry between two.
        O kept=probes.attr("get")(key);
        if(!kept.is_none())return deepcopy(kept);
    }
    O probe=call(global(g,"ffmpeg").attr("probe"),py::make_tuple(path),arguments);
    if(!key.is_none()) {
        if(py::len(probes)>=64)probes.attr("pop")(builtin("next")(builtin("iter")(probes)));
        probes[key]=deepcopy(probe);
    }
    return probe;
}
bool attached_picture(const O&stream) {
    return truth(stream.attr("get")("disposition",py::dict()).attr("get")("attached_pic",py::int_(0)));
}
// VideoMetadata from ffprobe; `video` receives the video stream's probe entry: the first
// that is not an attached picture (cover art, which an MP4 can list first), else the first,
// and `cover_first`, whether a picture stands before it. With
// `unknown_count`, a track with neither a frame count nor a duration (an elementary
// stream, which Load Video's file filter offers) counts 0: the loader counts its packets
// (video.py frame_count), and its frames are read to their end.
O probe_metadata(const py::dict&g,const O&path,const O&env,O&video,bool unknown_count=false,bool*cover_first=nullptr) {
    O probe=probe_file(g,path,env.attr("ffprobe"),py::dict());
    O format=probe.attr("get")("format",py::none());
    if(format.is_none())fail(PyExc_RuntimeError,"Failed to get video format. Please report.");
    video=py::none();
    for(py::handle sh:probe[py::str("streams")]) {
        O stream=py::reinterpret_borrow<O>(sh);
        if(!equal(stream[py::str("codec_type")],py::str("video")))continue;
        if(!attached_picture(stream)) {
            if(cover_first)*cover_first=!video.is_none();
            video=stream;
            break;
        }
        if(video.is_none())video=stream;
    }
    if(video.is_none())fail(PyExc_RuntimeError,"No video stream found in file");
    O width=video.attr("get")("width",py::none());
    if(width.is_none())fail(PyExc_RuntimeError,"No width found in video stream");
    width=builtin("int")(width);
    O height=video.attr("get")("height",py::none());
    if(height.is_none())fail(PyExc_RuntimeError,"No height found in video stream");
    height=builtin("int")(height);
    if(quarter_turn(video))std::swap(width,height);
    O rate=video.attr("get")("r_frame_rate",py::none());
    if(rate.is_none())fail(PyExc_RuntimeError,"No fps found in video stream");
    O numerator=builtin("int")(rate.attr("split")("/")[py::int_(0)]);
    O denominator=builtin("int")(rate.attr("split")("/")[py::int_(1)]);
    O fps=div(numerator,denominator);
    O count=video.attr("get")("nb_frames",py::none());
    if(count.is_none()) {
        O duration=video.attr("get")("duration",py::none());
        if(duration.is_none())duration=format.attr("get")("duration",py::none());
        if(duration.is_none()&&!unknown_count)fail(PyExc_RuntimeError,"No frame count or duration found in video stream. Unable to determine video length. Please report.");
        count=duration.is_none()?O(py::int_(0)):mul(builtin("float")(duration),fps);
    }
    count=builtin("int")(count);
    return global(g,"VideoMetadata")(py::arg("width")=width,py::arg("height")=height,
        py::arg("fps")=fps,py::arg("frame_count")=count);
}
O metadata(const py::dict&g,const O&path,const O&env) {O video;return probe_metadata(g,path,env,video);}
void loader_init(const py::dict&g,const O&self,const O&path,const O&env) {
    self.attr("path")=path; self.attr("ffmpeg_env")=env;
    O video;
    bool cover_first=false;
    self.attr("metadata")=probe_metadata(g,path,env,video,true,&cover_first);
    // FFmpeg's stream specifier of that stream: V skips attached pictures.
    self.attr("video_selector")=py::str(cover_first?"V:0":"v:0");
    // The probe entry Load Video detects the colour information from (video.py).
    self.attr("video_stream")=video;
    // Both readers convert YUV by the file's matrix tag; untagged HD video (the stored
    // size, as mpv guesses) is BT.709, as players show it, where FFmpeg assumes BT.601
    // (upstream chaiNNer #3053). None keeps FFmpeg's choice.
    O space=video.attr("get")("color_space","unknown");
    const bool untagged=equal(space,py::str("unknown")) || equal(space,py::str("unspecified"));
    self.attr("input_matrix")=untagged && high_definition(builtin("int")(video[py::str("width")]),builtin("int")(video[py::str("height")]))?O(py::str("bt709")):O(py::none());
}
// Load Video's audio, the file's audio streams; with a duration, only that much of them
// (the input's -t), which the audio mux then reads.
O audio_stream(const py::dict&g,const O&self,const O&duration) {
    O input=global(g,"ffmpeg").attr("input");
    if(duration.is_none())return input(self.attr("path")).attr("audio");
    return input(self.attr("path"),py::arg("t")=duration).attr("audio");
}

O container_encoders(const py::dict&g,const O&self) {
    // Each list ends at its first null.
    struct Container {const char*name;const char*encoders[10];};
    static const Container containers[]={
        {"MKV",{"H264","H265","VP9","FFV1","AV1","PRORES","H264_NVENC","H265_NVENC","AV1_NVENC"}},
        {"MP4",{"H264","H265","VP9","AV1","H264_NVENC","H265_NVENC","AV1_NVENC"}},
        {"MOV",{"H264","H265","PRORES","H264_NVENC","H265_NVENC"}},
        {"WEBM",{"VP9","AV1","AV1_NVENC"}},
        {"AVI",{"H264","H264_NVENC"}},
        {"GIF",{}},
    };
    for(const Container&container:containers) {
        if(!equal(self,member(g,"VideoFormat",container.name)))continue;
        py::list encoders;
        for(const char*const*encoder=container.encoders;*encoder;++encoder)encoders.append(member(g,"VideoEncoder",*encoder));
        return py::tuple(encoders);
    }
    graphpy::raise(PyExc_ValueError,fmt("Unknown container: {}",self));
}
O encoder_formats(const py::dict&g,const O&self) {
    py::list result;
    for(py::handle fh:global(g,"VideoFormat")) {
        O format=py::reinterpret_borrow<O>(fh);
        if(graphpy::contains(format.attr("encoders"),self))result.append(format);
    }
    return py::tuple(result);
}
O simple_format(const py::dict&g,const O&format,const O&quality) {
    py::dict containers,encoders;
    for(const auto&name: {"MP4_H264","MP4_H265","WEBM","GIF"}) {
        O key=member(g,"SimpleVideoFormat",name);
        const std::string n(name);
        containers[key]=member(g,"VideoFormat",n=="WEBM"?"WEBM":n=="GIF"?"GIF":"MP4");
        encoders[key]=member(g,"VideoEncoder",n=="WEBM"?"VP9":n=="MP4_H265"?"H265":"H264");
    }
    O container=containers[format],encoder=encoders[format];
    O crf=builtin("int")(mul(div(sub(py::int_(100),quality),py::int_(100)),py::int_(51)));
    const char*preset="ULTRA_FAST";
    if(cmp(quality,py::int_(95),Py_GT))preset="VERY_SLOW";
    else if(cmp(quality,py::int_(80),Py_GT))preset="SLOWER";
    else if(cmp(quality,py::int_(60),Py_GT))preset="SLOW";
    else if(cmp(quality,py::int_(50),Py_GE))preset="MEDIUM";
    else if(cmp(quality,py::int_(35),Py_GT))preset="FAST";
    else if(cmp(quality,py::int_(20),Py_GT))preset="VERY_FAST";
    return py::make_tuple(container,encoder,member(g,"VideoPreset",preset),crf);
}

// Once termination starts, attempt every owned-handle cleanup even when a pipe
// close fails (notably BrokenPipeError). The first error remains observable.
void abort_process(const O&p) {
    std::exception_ptr error;
    auto attempt=[&](auto action) {try {action();}catch(...) {if(!error)error=std::current_exception();}};
    attempt([&](){if(p.attr("poll")().is_none())p.attr("terminate")();});
    for(const char*name: {"stdin","stdout","stderr"})attempt([&](){
        O pipe=p.attr(name);if(!pipe.is_none())pipe.attr("close")();
    });
    attempt([&](){
        try {p.attr("wait")(py::arg("timeout")=5);}
        catch(const py::error_already_set&e) {
            O timeout=py::module_::import("subprocess").attr("TimeoutExpired");
            if(!e.matches(timeout.ptr()))throw;
            p.attr("kill")();p.attr("wait")();
        }
    });
    if(error)std::rethrow_exception(error);
}

struct PipeCloser {
    O pipe;
    std::mutex mutex;
    std::condition_variable condition;
    bool done=false;
    std::exception_ptr error;
    explicit PipeCloser(O p):pipe(std::move(p)) {}
};

// How long an encoder whose run ended early gets, after its end of input, to encode the
// frames it holds (an encoder's look-ahead) and close its file, before it is terminated
// (WriterResource::end_seconds, which a test shortens).
constexpr double encoder_end_seconds=120;

// A run that ended early leaves the frames already handed to FFmpeg just as the
// original writer's buffered-pipe EOF did: FFmpeg gets its end of input and closes
// its file. Only a stalled encoder is terminated. Closing a
// BufferedWriter can itself block, so native ownership includes its close
// worker and an unconditional GIL-free join; a worker is never detached.
void abort_writer(const O&p,double seconds) {
    if(truth(py::module_::import("sys").attr("is_finalizing")())) {
        // A new GIL-acquiring thread cannot start safely during finalization.
        abort_process(p);return;
    }
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
    auto state=std::make_shared<PipeCloser>(p.attr("stdin"));
    std::exception_ptr error;
    auto remember=[&](){if(!error)error=std::current_exception();};
    std::thread closer;
    try {
        closer=std::thread([state](){
            // The caller retains state until after join, so no Python field
            // of PipeCloser can be decref'd by the worker after releasing GIL.
            py::gil_scoped_acquire gil;
            try {if(!state->pipe.is_none())state->pipe.attr("close")();}
            catch(...) {state->error=std::current_exception();}
            {std::lock_guard<std::mutex> lock(state->mutex);state->done=true;}
            state->condition.notify_one();
        });
    } catch(...) {
        error=std::current_exception();
        try {abort_process(p);}catch(...) {}
        std::rethrow_exception(error);
    }
    struct Join {
        std::thread&thread;
        ~Join() {if(thread.joinable()){py::gil_scoped_release release;thread.join();}}
    } join{closer};
    bool closed=false;
    {
        py::gil_scoped_release release;
        std::unique_lock<std::mutex> lock(state->mutex);
        closed=state->condition.wait_until(lock,deadline,[&](){return state->done;});
    }
    const O timeout=py::module_::import("subprocess").attr("TimeoutExpired");
    auto wait=[&](double seconds) {
        try {p.attr("wait")(py::arg("timeout")=seconds);return true;}
        catch(const py::error_already_set&e) {if(!e.matches(timeout.ptr()))remember();return false;}
    };
    bool reaped=false;
    if(closed) {
        if(state->error)error=state->error;
        const double seconds=std::chrono::duration<double>(deadline-std::chrono::steady_clock::now()).count();
        reaped=wait(seconds>0?seconds:0);
    }
    if(!reaped) {
        bool terminated=true;
        try {if(p.attr("poll")().is_none())p.attr("terminate")();}
        catch(...) {remember();terminated=false;}
        if(terminated)reaped=wait(5);
        if(!reaped) {
            try {p.attr("kill")();}catch(...) {remember();}
            reaped=wait(5);
        }
    }
    bool pending;
    {std::lock_guard<std::mutex> lock(state->mutex);pending=!state->done;}
#ifdef _WIN32
    if(pending) {
        // Cancel only synchronous I/O issued by this owned close thread. This
        // also unblocks it if process termination failed. ERROR_NOT_FOUND can
        // occur just before the worker enters WriteFile, so retry while waiting
        // for completion. Polling is bounded; the mandatory join is not a claim
        // of a universal shutdown deadline if the OS denies cancellation or a
        // foreign Python close callback never returns. Never detach that worker.
        const auto cancellation_deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while(pending) {
            if(!CancelSynchronousIo(closer.native_handle())) {
                const DWORD status=GetLastError();
                if(status!=ERROR_NOT_FOUND) {
                    try {PyErr_SetFromWindowsErr(static_cast<int>(status));throw py::error_already_set();}
                    catch(...) {remember();}
                }
            }
            {
                py::gil_scoped_release release;
                std::unique_lock<std::mutex> lock(state->mutex);
                pending=!state->condition.wait_for(lock,std::chrono::milliseconds(10),[&](){return state->done;});
            }
            if(std::chrono::steady_clock::now()>=cancellation_deadline)break;
        }
    }
#else
    (void)pending;
#endif
    {py::gil_scoped_release release;closer.join();}
    if(!error && state->error)error=state->error;
    // After cancellation the raw pipe finally closes, which can let an encoder
    // whose first termination attempt failed consume EOF and exit naturally.
    if(!reaped) {
        try {p.attr("wait")(py::arg("timeout")=5);}
        catch(...) {remember();}
    }
    if(error)std::rethrow_exception(error);
}

// Own only processes created by this writer; never a process merely assigned
// by an external caller. abort() ends the owned encoder and leaves its file as it is.
// FFmpeg's stderr (errors only: -loglevel error) drains on a daemon thread into its last
// 4 KiB, so the encoder never blocks on a full pipe. The thread reads its own duplicate
// of the pipe, which no other cleanup closes, and ends when FFmpeg exits.
struct EncoderLog {
    O thread=py::none(),tail=py::bytearray(),pipe=py::none();
    void start(const O&process) {
        pipe=process.attr("stderr");
        if(pipe.is_none())return; // A caller-supplied process without a stderr pipe.
        O os=py::module_::import("os");
        O fd=os.attr("dup")(pipe.attr("fileno")());
        O read=os.attr("read"),close=os.attr("close"),buffer=tail;
        O drain=py::cpp_function([read,close,fd,buffer]() {
            try {
                for(O chunk=read(fd,65536);truth(chunk);chunk=read(fd,65536)) {
                    buffer.attr("extend")(chunk);
                    const Py_ssize_t excess=PyObject_Length(buffer.ptr())-4096;
                    if(excess>0 && PySequence_DelSlice(buffer.ptr(),0,excess)<0)throw py::error_already_set();
                }
            } catch(...) {close(fd);throw;}
            close(fd);
        });
        try {
            thread=py::module_::import("threading").attr("Thread")(py::arg("target")=drain,py::arg("daemon")=true);
            thread.attr("start")();
        } catch(...) {thread=py::none();close(fd);throw;}
    }
    // FFmpeg's message once it has exited: what the drain kept, decoded. The drain read
    // its own duplicate, so FFmpeg's pipe closes here.
    O text() {
        if(!thread.is_none())thread.attr("join")(py::arg("timeout")=5);
        if(!pipe.is_none())pipe.attr("close")();
        O lines=builtin("bytes")(tail).attr("decode")("utf-8","replace").attr("splitlines")();
        return py::str("\n").attr("join")(lines).attr("strip")();
    }
};

class WriterResource {
public:
    O process=py::none();
    O size=py::none();
    // The file FFmpeg writes (writer_open): never deleted once it holds a frame.
    O file=py::none();
    // A weak reference to the node's context, whose run warnings reach the user (save_video).
    O context=py::none();
    EncoderLog log;
    bool completed=false;
    bool aborted=false;
    bool ended=false; // writer_end ran
    double end_seconds=encoder_end_seconds;
    void abort() {
        if(completed || aborted)return;
        aborted=true;
        if(!process.is_none()) {O p=process; process=py::none(); abort_writer(p,end_seconds);}
    }
    ~WriterResource() {
        if(!Py_IsInitialized())return;
        try {abort();}
        catch(py::error_already_set &e) {e.discard_as_unraisable("video writer owned-process cleanup");}
        catch(...) {}
    }
};
std::shared_ptr<WriterResource> resource(const O&self) {
    if(py::hasattr(self,"_native_video_resource"))return self.attr("_native_video_resource").cast<std::shared_ptr<WriterResource>>();
    auto owned=std::make_shared<WriterResource>();
    self.attr("_native_video_resource")=py::cast(owned); return owned;
}
// Tells the user `message` as a run warning through the node's context, or logs it once the
// context is gone (or the writer has none).
void tell(const py::dict&g,const std::shared_ptr<WriterResource>&state,const O&message) {
    O context=state->context.is_none()?O(py::none()):O(state->context());
    if(context.is_none())global(g,"logger").attr("warning")(message);
    else context.attr("warn")(message);
}
// The first of <name><suffix><ext> beside `final`, then <name>-2<suffix><ext>, -3 and so on,
// that `take` claims: take raises FileExistsError for a name in use, and any other error of
// take propagates.
template<class Take> O claim_beside(const py::dict&g,const O&final,const char*suffix,Take take) {
    O parts=global(g,"os").attr("path").attr("splitext")(final);
    for(int n=1;n<=10000;++n) {
        O name=n==1?O(py::str("{}{}{}").attr("format")(parts[py::int_(0)],suffix,parts[py::int_(1)]))
                   :O(py::str("{}-{}{}{}").attr("format")(parts[py::int_(0)],n,suffix,parts[py::int_(1)]));
        try {take(name);return name;}
        catch(const py::error_already_set&e) {if(!e.matches(PyExc_FileExistsError))throw;}
    }
    graphpy::raise(PyExc_FileExistsError,fmt("No free name beside {}",final));
}
// The files that writers of this process claimed (claim_file) and still write or finish: a
// completed run never renames its video onto another writer's file (writer_close).
py::set&claimed() {
    static py::set*names=new py::set();
    return *names;
}
// `path` when no file is there, else the first free name beside it (<name>-2<ext>, -3 and so
// on), created empty so that no other writer takes it.
O claim_file(const py::dict&g,const O&path) {
    O name=claim_beside(g,path,"",[](const O&name){builtin("open")(name,"xb").attr("close")();});
    claimed().add(name);
    return name;
}
// Gives up the writer's claim on its file (claimed) once its video is finished or kept.
void release_claim(const std::shared_ptr<WriterResource>&state) {
    if(!state->file.is_none())claimed().attr("discard")(state->file);
}
// Whether the file at `path` is one another writer claimed (not `own`). Compared by file identity
// (os.path.samefile: the volume and file id on Windows, device and inode elsewhere), so a name
// that differs only in letter case on a file system that ignores case is the same file; the
// claimed names are created at the claim, so each exists while it is claimed.
bool claimed_by_another(const py::dict&g,const O&path,const O&own) {
    if(claimed().size()==0)return false;
    O os=global(g,"os");
    if(!truth(os.attr("path").attr("exists")(path)))return false;
    // A copy: other threads' writers claim and release while the stat calls let go of the GIL.
    for(py::handle h:py::list(claimed())) {
        O name=py::reinterpret_borrow<O>(h);
        if(!equal(name,own) && truth(os.attr("path").attr("exists")(name)) && truth(os.attr("path").attr("samefile")(name,path)))
            return true;
    }
    return false;
}
// Starts FFmpeg for frames of width x height. With launch false it only makes the
// command, so a run of one chosen frame (save_video.py Writer.save_frame) fails where the
// video's first frame would. A command that cannot be made or started is logged and
// gives false: the frame's write then reports it.
bool writer_open(const py::dict&g,const O&self,const O&width,const O&height,bool launch) {
    if(!self.attr("out").is_none())return true;
    if(resource(self)->aborted)fail(PyExc_RuntimeError,"Video writer was aborted");
    // HEVC and AV1 NVENC would round an odd size up without a word. A container that does
    // not use the encoder named (GIF uses none; Simple mode names H.264) has no such rule.
    if(graphpy::contains(self.attr("container").attr("encoders"),self.attr("encoder")) && graphpy::contains(py::make_tuple(member(g,"VideoEncoder","H264"),member(g,"VideoEncoder","H265"),
        member(g,"VideoEncoder","H264_NVENC"),member(g,"VideoEncoder","H265_NVENC"),member(g,"VideoEncoder","AV1_NVENC")),self.attr("encoder")))
        graphpy::require(equal(mod(height,py::int_(2)),py::int_(0)) && equal(mod(width,py::int_(2)),py::int_(0)),
            fmt("The \"{}\" encoder requires an even-number frame resolution.",self.attr("encoder").attr("value")));
    try {
        // Frames are piped as the writer's pipe_format (save_video.py): gbrp16le RGB or the
        // planes' own format, with the planes' colour tags (Writer.input_options). Frames with
        // their own times (Writer.frame_times) go as NUT packets that carry them (TimedPipe),
        // which hold the format and size; the others as rawvideo at the FPS.
        py::dict input=self.attr("frame_times").is_none()
            ?dict({{"format",py::str("rawvideo")},{"pix_fmt",self.attr("pipe_format")},
                {"s",py::str("{}x{}").attr("format")(width,height)},{"r",self.attr("fps")},{"loglevel",py::str("error")}})
            :dict({{"format",py::str("nut")},{"loglevel",py::str("error")}});
        for(auto item:py::dict(self.attr("input_options")))input[item.first]=item.second;
        O stream=call(global(g,"ffmpeg").attr("input"),py::make_tuple("pipe:"),input);
        O output=stream.attr("output");
        py::dict params=keyword_mapping(output,self.attr("output_params"));
        if(params.contains("loglevel"))
            graphpy::raise(PyExc_TypeError,fmt("{} got multiple values for keyword argument 'loglevel'",function_label(output)));
        params["loglevel"]="error";
        if(launch) {
            // FFmpeg writes the video under the first free name of the path's own (the path,
            // else <name>-2<ext>, ...; save_video.py claim_video_file): what is on the disk at
            // any moment plays as far as it got.
            O file=global(g,"claim_video_file")(self.attr("save_path"));
            resource(self)->file=file;params["filename"]=file;
        }
        // Save Video's colour options (save_video.py Writer.colour_options), in place.
        self.attr("colour_options")(params,width,height);
        stream=call(output,py::tuple(),params).attr("overwrite_output")();
        O global_args=stream.attr("global_args");
        stream=call(global_args,star_arguments(global_args,self.attr("global_params")));
        if(!launch)return true;
        O process=stream.attr("run_async")(py::arg("pipe_stdin")=true,py::arg("pipe_stdout")=false,
            py::arg("pipe_stderr")=true,py::arg("cmd")=self.attr("ffmpeg_env").attr("ffmpeg"));
        auto state=resource(self);state->process=process;state->completed=false;
        state->size=py::make_tuple(width,height);
        state->log=EncoderLog();
        try {state->log.start(process);}
        catch(...) {state->abort();throw;} // Undrained stderr could block the encoder.
        self.attr("out")=process;
        return true;
    } catch(const py::error_already_set&e) {
        // FFmpeg got no frame, so the file it was given holds none.
        auto state=resource(self);
        if(!state->file.is_none()) {
            O file=state->file,os=global(g,"os");
            release_claim(state);state->file=py::none();
            if(truth(os.attr("path").attr("exists")(file)))os.attr("remove")(file);
        }
        if(!e.matches(PyExc_Exception))throw;
        GraphHandledException handled(e);
        global(g,"logger").attr("warning")("Failed to open video writer",py::arg("exc_info")=e.value());
        return false;
    }
}
void writer_start(const py::dict&g,const O&self,const O&width,const O&height) {writer_open(g,self,width,height,true);}
// The start's checks without FFmpeg (a run of one chosen frame): the error the video's
// first frame would raise.
void writer_check(const py::dict&g,const O&self,const O&width,const O&height) {
    if(!writer_open(g,self,width,height,false))fail(PyExc_RuntimeError,"Failed to open video writer");
}
O frame_payload(const py::dict&g,const O&frame) {
    // Keep ndarray subclasses and custom quantizers on their original tobytes
    // protocol. Ordinary contiguous frames can expose exactly those C-order
    // bytes without allocating another full frame. The memoryview owns its
    // exporter through every blocking/partial write and denies sink mutation.
    O array_type=global(g,"np").attr("ndarray");
    if(reinterpret_cast<PyObject*>(Py_TYPE(frame.ptr()))==array_type.ptr()) {
        O view=steal(PyMemoryView_FromObject(frame.ptr()));
        const Py_buffer*buffer=PyMemoryView_GET_BUFFER(view.ptr());
        if(buffer->len>0 && PyBuffer_IsContiguous(buffer,'C'))
            return view.attr("cast")("B").attr("toreadonly")();
    }
    return frame.attr("tobytes")();
}
void write_frame_payload(const O&write,const O&payload) {
    // A blocking BufferedWriter normally consumes the full buffer. Honor a
    // short write without dropping the tail, and reject nonblocking/no-progress
    // results instead of spinning or silently emitting a truncated frame.
    if(!PyBytes_CheckExact(payload.ptr()) && !PyMemoryView_Check(payload.ptr())) {
        write(payload); // Preserve the public custom tobytes/write protocol.
        return;
    }
    const Py_ssize_t total=PyObject_Length(payload.ptr());
    if(total<0)throw py::error_already_set();
    Py_ssize_t offset=0;
    O remaining=payload,view=py::none();
    for(;;) {
        O written=write(remaining);
        if(written.is_none())fail(PyExc_BlockingIOError,"Video pipe write made no progress");
        const Py_ssize_t count=PyNumber_AsSsize_t(written.ptr(),PyExc_OverflowError);
        if(count==-1 && PyErr_Occurred())throw py::error_already_set();
        if(count<0 || count>total-offset)fail(PyExc_OSError,"Invalid video pipe write count");
        if(count==0 && offset<total)fail(PyExc_BlockingIOError,"Video pipe write made no progress");
        offset+=count;
        if(offset==total)return;
        if(view.is_none())view=PyMemoryView_Check(payload.ptr())?payload:steal(PyMemoryView_FromObject(payload.ptr()));
        remaining=view[py::slice(py::int_(offset),py::int_(total),py::int_(1))];
    }
}
// Names FFmpeg, its exit code and the tail of what it printed.
std::string encoder_stopped(const O&self,const O&code) {
    O message=resource(self)->log.text();
    O text=py::str("FFmpeg stopped while Save Video was writing the video (exit code {})").attr("format")(code);
    if(truth(message))text=py::str("{}: {}").attr("format")(text,message);
    return text.cast<std::string>();
}
// An encoder that exits early (a rejected option, a crash, a full disk) closes its end
// of the pipe, so writing fails as Broken pipe or, on Windows, [Errno 22]. Once FFmpeg
// has exited, name it, its exit code and its message instead (upstream chaiNNer #3109);
// while it still runs, the pipe error stands.
void raise_if_encoder_stopped(const O&self,const py::error_already_set&error) {
    if(!error.matches(PyExc_OSError))return;
    // Only the OS's dead-pipe errors, not this writer's own short-write errors.
    O number=error.value().attr("errno"),errno_codes=py::module_::import("errno");
    if(!equal(number,errno_codes.attr("EPIPE")) && !equal(number,errno_codes.attr("EINVAL")))return;
    O code;
    try {code=self.attr("out").attr("wait")(py::arg("timeout")=5);}
    catch(const py::error_already_set&e) {
        if(e.matches(py::module_::import("subprocess").attr("TimeoutExpired").ptr()))return;
        throw;
    }
    py::error_already_set original=error;
    py::raise_from(original,PyExc_RuntimeError,encoder_stopped(self,code).c_str());
    throw py::error_already_set();
}
void writer_frame(const py::dict&g,const O&self,const O&image,const O&prepared) {
    auto state=resource(self);
    if(state->size.is_none())state->size=self.attr("first_frame")(image);
    if(self.attr("out").is_none()) {
        self.attr("start")(state->size[py::int_(0)],state->size[py::int_(1)]);
    }
    self.attr("check_frame")(image,state->size);
    // A prepared frame is the payload computed ahead.
    O frame=prepared.is_none()?O(self.attr("payload")(image)):O(prepared.attr("result")());
    if(!self.attr("out").is_none() && !self.attr("out").attr("stdin").is_none()) {
        O write=self.attr("out").attr("stdin").attr("write"),payload=frame_payload(g,frame);
        O timed=self.attr("timed_pipe");
        try {
            if(timed.is_none())write_frame_payload(write,payload);
            // The frame as NUT: its packet, after the header at the first frame.
            else for(py::handle chunk:timed.attr("packets")(payload))write_frame_payload(write,py::reinterpret_borrow<O>(chunk));
        }
        catch(const py::error_already_set&e) {raise_if_encoder_stopped(self,e);throw;}
    }
    else fail(PyExc_RuntimeError,"Failed to open video writer");
}

// Load Video's audio is ffmpeg.input(path).audio: the file the mux reads it from.
O audio_source(const O&self) {return self.attr("audio").attr("node").attr("kwargs")[py::str("filename")];}
// Where Load Video's audio stream starts (its input's -ss, video.py get_audio_stream: a
// Range from Start > 0), in seconds; 0 for audio read from the file's start.
O audio_start(const O&audio) {return audio.attr("node").attr("kwargs").attr("get")("ss",py::int_(0));}
// The audio as the mux reads it: shifted so that its time of the source's first video frame
// (its video_start, video.py get_audio_stream; 0 when it has none) is the video's start,
// by the input's -itsoffset, which a copy keeps.
O aligned_audio(const py::dict&g,const O&audio) {
    const double shift=py::getattr(audio,"video_start",py::float_(0.0)).cast<double>();
    if(shift==0.0)return audio;
    py::dict kwargs(audio.attr("node").attr("kwargs"));
    O filename=kwargs.attr("pop")("filename");
    kwargs["itsoffset"]=py::float_(-shift);
    return call(global(g,"ffmpeg").attr("input"),py::make_tuple(filename),kwargs).attr("audio");
}
py::list audio_streams(const py::dict&g,const O&self) {
    // The audio streams of the audio's source file, as ffprobe reports them.
    O probe=global(g,"ffmpeg").attr("probe")(audio_source(self),py::arg("cmd")=self.attr("ffmpeg_env").attr("ffprobe"));
    py::list streams;
    for(py::handle sh:probe[py::str("streams")]) {
        O stream=py::reinterpret_borrow<O>(sh);
        if(equal(stream.attr("get")("codec_type"),py::str("audio")))streams.append(stream);
    }
    return streams;
}
py::dict audio_options(const py::dict&g,const O&self,const O&settings) {
    // The mux writes a temporary file too, whose .tmp name picks no muxer.
    py::dict p=dict({{"vcodec",py::str("copy")},{"acodec",py::str("copy")},{"format",self.attr("container").attr("muxer")}});
    if(equal(self.attr("container"),member(g,"VideoFormat","WEBM"))) {
        if(graphpy::contains(py::make_tuple(member(g,"AudioSettings","TRANSCODE"),member(g,"AudioSettings","AUTO")),settings)) {
            // libopus takes at most 256 kb/s per channel, so min(320k, 256k x channels) for
            // each output stream: a mono stream gets 256k (b:a:N, which wins over b:a), where
            // 320k failed; streams of two or more channels keep 320k.
            p["acodec"]="libopus";p["b:a"]="320k";
            // libopus takes only the Vorbis channel layouts and at most 8 channels, where
            // AC-3's 5.1(side) failed: aformat picks the nearest it takes.
            p["af"]="aformat=channel_layouts=mono|stereo|3.0|quad|5.0|5.1|6.1|7.1";
            const py::list streams=audio_streams(g,self);
            for(size_t i=0;i<streams.size();++i)
                if(equal(O(streams[i]).attr("get")("channels"),py::int_(1)))p[py::str("b:a:{}").attr("format")(i)]="256k";
        } else graphpy::raise(PyExc_ValueError,fmt("WebM does not support {}",settings));
    } else if(equal(settings,member(g,"AudioSettings","TRANSCODE"))) {
        p["acodec"]="aac";p["b:a"]="320k";
    }
    if(truth(self.attr("faststart")))p["movflags"]="faststart"; // the encode pass wrote a fragmented file
    p["loglevel"]="error"; // FFmpeg's stderr is then its error alone, which a failed mux reports.
    return p;
}
// The video at `source` with the audio, written through a temporary file of `dest`: that
// target, uncommitted, or None when there is no audio to carry. `early`: the run ended before
// the video did, so the audio is cut to the video's length.
O mux_audio(const py::dict&g,const O&self,const O&source,const O&dest,bool early) {
    // chaiNNer's own FFmpeg muxes the audio after the video (upstream chaiNNer v0.25.1).
    // Auto copies the audio and, when the container cannot hold the copy, transcodes it
    // as Transcode does. Audio the mux cannot carry fails the run instead of leaving a
    // silent video (upstream chaiNNer #3331); a source without audio has none to carry.
    if(self.attr("audio").is_none())return py::none();
    O container=self.attr("container"),settings=self.attr("audio_settings");
    O os=global(g,"os"),ffmpeg=global(g,"ffmpeg"),logger=global(g,"logger");
    // An early end with frame times (Writer.early_end) gives its last frame its duration and
    // cuts the audio at that frame's end; else -shortest ends the output with the video.
    O end=early?O(self.attr("early_end")()):O(py::none());
    auto options=[&](const O&chosen) {
        py::dict p=audio_options(g,self,chosen);
        if(!end.is_none()) {p["bsf:v"]=end[py::int_(0)];p["t"]=end[py::int_(1)];}
        else if(early)p["shortest"]=py::none();
        return p;
    };
    O auto_settings=member(g,"AudioSettings","AUTO");
    O start=audio_start(self.attr("audio"));
    if(equal(settings,auto_settings) && cmp(start,py::int_(0),Py_GT)) {
        // FFmpeg 5.1 copies audio cut at a Range's Start from a packet before Start: an MP4's
        // edit list hides the extra audio from players that read one, a Matroska file
        // plays it (1.26 s before the video in test_save_video_audio.py). A transcode
        // starts at Start to the sample. Copy refuses such audio (save_video).
        logger.attr("info")(py::str("Auto transcodes the audio from {} s: a copy would start before the video's first frame").attr("format")(start));
        settings=member(g,"AudioSettings","TRANSCODE");
    }
    if(equal(settings,auto_settings) && equal(container,member(g,"VideoFormat","MP4"))) {
        // FFmpeg 6.1 and later copy PCM and FLAC into MP4, which many players cannot play;
        // FFmpeg 5.1.2 refused the copy, so Auto transcoded them, and still does. Copy copies.
        for(py::handle sh:audio_streams(g,self)) {
            O codec=py::reinterpret_borrow<O>(sh).attr("get")("codec_name",py::str(""));
            if(truth(codec.attr("startswith")("pcm_")) || equal(codec,py::str("flac"))) {
                logger.attr("info")(py::str("Auto transcodes the {} audio: players often cannot play it in an .mp4 file").attr("format")(codec));
                settings=member(g,"AudioSettings","TRANSCODE");
                break;
            }
        }
    }
    if(equal(container,member(g,"VideoFormat","MOV")) && !equal(settings,member(g,"AudioSettings","TRANSCODE"))) {
        // FFmpeg stores WMA in a MOV under a tag no reader knows, without an error: the
        // video would have audio that nothing can play.
        for(py::handle sh:audio_streams(g,self)) {
            O codec=py::reinterpret_borrow<O>(sh).attr("get")("codec_name",py::str(""));
            if(!truth(codec.attr("startswith")("wma")))continue;
            if(equal(settings,member(g,"AudioSettings","COPY")))
                graphpy::raise(PyExc_RuntimeError,py::str("Save Video could not copy the {} audio into the .mov file: nothing could read it there. Set Audio to Auto or Transcode to re-encode it.").attr("format")(codec));
            logger.attr("info")(py::str("Auto transcodes the {} audio, which nothing can read in a .mov file").attr("format")(codec));
            settings=member(g,"AudioSettings","TRANSCODE");
            break;
        }
    }
    py::dict params=options(settings); // A WebM Copy raises before the mux.
    bool transcode_on_failure=equal(settings,auto_settings) && equal(params["acodec"],py::str("copy"));
    // The mux writes a temporary file of dest, which replaces the file there at the commit.
    O av=global(g,"atomic_target")(dest);
    try {
        logger.attr("debug")(fmt("Attempting to process audio from: {}",self.attr("audio")));
        O video=ffmpeg.attr("input")(source),audio=aligned_audio(g,self.attr("audio"));
        bool muxed=false;
        for(;;) {
            O output=call(ffmpeg.attr("output"),py::make_tuple(video,audio,av.attr("temp")),params).attr("overwrite_output")();
            try {ffmpeg.attr("run")(output,py::arg("cmd")=self.attr("ffmpeg_env").attr("ffmpeg"),py::arg("capture_stdout")=true,py::arg("capture_stderr")=true);muxed=true;break;}
            catch(const py::error_already_set&e) {
                if(!e.matches(ffmpeg.attr("Error").ptr()))throw;
                GraphHandledException handled(e);
                O stderr_bytes=e.value().attr("stderr");
                O message=stderr_bytes.is_none()?O(builtin("str")(e.value())):O(stderr_bytes.attr("decode")("utf-8","replace").attr("strip")());
                py::list streams=audio_streams(g,self);
                if(streams.empty()) {
                    logger.attr("warning")(fmt("The audio source has no audio stream, so the video is saved without audio: {}",audio_source(self)));
                    break; // finish_video finishes the video alone
                }
                O codec=streams[0].attr("get")("codec_name","unknown");
                O ext=container.attr("value");
                if(transcode_on_failure) {
                    logger.attr("info")(py::str("Auto transcodes the {} audio, which the .{} file cannot hold as a copy: {}").attr("format")(codec,ext,message));
                } else if(equal(params["acodec"],py::str("copy"))) {
                    graphpy::raise(PyExc_RuntimeError,py::str("Save Video could not copy the {} audio into the .{} file. Set Audio to Auto or Transcode to re-encode it. FFmpeg: {}").attr("format")(codec,ext,message));
                } else {
                    graphpy::raise(PyExc_RuntimeError,py::str("Save Video could not transcode the {} audio to {} for the .{} file. FFmpeg: {}").attr("format")(codec,params["acodec"],ext,message));
                }
            }
            params=options(member(g,"AudioSettings","TRANSCODE"));transcode_on_failure=false;
        }
        if(!muxed) {av.attr("abandon")();return py::none();}
        if(truth(os.attr("path").attr("exists")(av.attr("temp"))))return av;
        graphpy::raise(PyExc_RuntimeError,fmt("Expected output file not created: {}",av.attr("temp")));
    } catch(const py::error_already_set&e) {
        GraphHandledException handled(e);
        av.attr("abandon")(); // A failed mux can leave FFmpeg's empty or partial output behind.
        throw;
    }
}
// Moves `source` to a free name beside `final`: <name><suffix><ext>, else <name>-2<suffix><ext>,
// -3 and so on; it never replaces a file. None when the move fails, and the file stays at source.
O keep_beside(const py::dict&g,const O&source,const O&final,const char*suffix) {
    O os=global(g,"os");
    const bool windows=equal(py::module_::import("sys").attr("platform"),py::str("win32"));
    try {
        return claim_beside(g,final,suffix,[&](const O&name) {
            // os.rename replaces a file on POSIX, where a hard link fails on an existing name instead.
            if(windows)os.attr("rename")(source,name);
            else {os.attr("link")(source,name);os.attr("remove")(source);}
        });
    } catch(const py::error_already_set&e) {
        GraphHandledException handled(e);
        global(g,"logger").attr("warning")(fmt("Could not keep the video {} beside the path",source),py::arg("exc_info")=e.value());
        return py::none();
    }
}
// A temporary file's owner deletes it when it is freed: an owner never freed keeps it.
void keep_alive(const O&owner) {
    static py::list*held=new py::list();
    held->append(owner);
}
// The finished encode at `source`, kept after a failure that came after FFmpeg exited 0:
// moved beside the path (keep_beside; left where it is without a suffix), or left at source
// when that fails, and never deleted later. Raises error's type with its text and the
// sentence `kept` naming where it is.
[[noreturn]] void keep_encode(const py::dict&g,const std::shared_ptr<WriterResource>&state,const O&owner,const O&source,
    const O&final,const char*suffix,const char*kept,const py::error_already_set&error) {
    O name=suffix?keep_beside(g,source,final,suffix):py::none();
    if(name.is_none()) {
        name=source;
        keep_alive(owner);
    }
    state->completed=true;
    release_claim(state);
    O text=py::str("{} {}").attr("format")(builtin("str")(error.value()),py::str(kept).attr("format")(name));
    py::error_already_set original=error;
    // ffmpeg.Error is made from FFmpeg's command and output, not a message: its note goes on a
    // RuntimeError raised from it.
    PyObject*type=error.matches(global(g,"ffmpeg").attr("Error").ptr())?PyExc_RuntimeError:error.type().ptr();
    py::raise_from(original,type,text.cast<std::string>().c_str());
    throw py::error_already_set();
}
// A completed run's finished video (`finished`'s temporary file) that cannot go onto `path` (its
// rename was refused, or another writer of this process writes that file, `why` saying which):
// kept under FFmpeg's own name when that is not the path, else under the next free name beside
// it, and the user is told. The name it is under.
O keep_refused(const py::dict&g,const std::shared_ptr<WriterResource>&state,const O&finished,const O&file,const O&path,
    const O&why) {
    O os=global(g,"os"),logger=global(g,"logger"),source=finished.attr("temp"),kept=py::none();
    if(!equal(file,path)) {
        try {os.attr("replace")(source,file);kept=file;}
        catch(const py::error_already_set&e) {
            if(!e.matches(PyExc_OSError))throw;
            GraphHandledException handled(e);
            logger.attr("warning")(fmt("Could not keep the finished video as {}",file),py::arg("exc_info")=e.value());
        }
    }
    if(kept.is_none())kept=keep_beside(g,source,path,"");
    if(kept.is_none()) {kept=source;keep_alive(finished);}
    tell(g,state,py::str("Save Video saved the finished video as {}: {} could not be replaced {}.").attr("format")(kept,path,why));
    return kept;
}
// Removes FFmpeg's own file once the finished video is at `kept`. One that another program holds
// open stays, and the user is told.
void drop_encode(const py::dict&g,const std::shared_ptr<WriterResource>&state,const O&file,const O&kept) {
    O os=global(g,"os");
    if(equal(file,kept) || !truth(os.attr("path").attr("exists")(file)))return;
    try {os.attr("remove")(file);}
    catch(const py::error_already_set&e) {
        if(!e.matches(PyExc_OSError))throw;
        GraphHandledException handled(e);
        global(g,"logger").attr("warning")(fmt("Could not remove {}",file),py::arg("exc_info")=e.value());
        // Windows's sharing violation (ERROR_SHARING_VIOLATION, 32) is a file another program
        // holds open; any other error is told as the system gives it.
        const bool held=equal(py::getattr(e.value(),"winerror",py::none()),py::int_(32));
        O why=held?O(py::str("because another program has it open")):O(py::str("({})").attr("format")(e.value()));
        tell(g,state,py::str("The finished video is at {}; {}, FFmpeg's copy of it, could not be removed {}.").attr("format")(kept,file,why));
    }
}
// The video alone at `source` as the finished file at `dest`, written through a temporary file
// of dest: that target, uncommitted, or None when source is dest and already finished. The
// fragmented MP4 or MOV of the encode pass (Writer.faststart) gets its index in front by a
// stream copy; any other file is moved. `early`: a run that ended early, whose last frame gets its
// own duration by the copy where it has frame times (Writer.early_end).
O finish_video(const py::dict&g,const O&self,const O&source,const O&dest,bool early=false) {
    const bool fragmented=truth(self.attr("faststart"));
    O end=early?O(self.attr("early_end")()):O(py::none());
    if(!fragmented && end.is_none() && equal(source,dest))return py::none();
    O out=global(g,"atomic_target")(dest);
    try {
        if(fragmented || !end.is_none()) {
            O ffmpeg=global(g,"ffmpeg");
            py::dict p=dict({{"vcodec",py::str("copy")},{"format",self.attr("container").attr("muxer")}});
            if(fragmented)p["movflags"]="faststart";
            p["loglevel"]="error";
            if(!end.is_none())p["bsf:v"]=end[py::int_(0)];
            O copy=call(ffmpeg.attr("output"),py::make_tuple(ffmpeg.attr("input")(source),out.attr("temp")),p).attr("overwrite_output")();
            ffmpeg.attr("run")(copy,py::arg("cmd")=self.attr("ffmpeg_env").attr("ffmpeg"),py::arg("capture_stdout")=true,py::arg("capture_stderr")=true);
        } else global(g,"os").attr("replace")(source,out.attr("temp"));
    } catch(const py::error_already_set&e) {
        GraphHandledException handled(e);
        out.attr("abandon")(); // A failed copy can leave FFmpeg's partial output behind.
        throw;
    }
    return out;
}
// The video frames in `file` as ffprobe counts its packets; None when it does not say.
O video_frames(const py::dict&g,const O&self,const O&file) {
    O probe=global(g,"ffmpeg").attr("probe")(file,py::arg("cmd")=self.attr("ffmpeg_env").attr("ffprobe"),
        py::arg("select_streams")="v:0",py::arg("count_packets")=py::none());
    py::list streams=probe[py::str("streams")];
    if(streams.empty())return py::int_(0);
    O count=O(streams[0]).attr("get")("nb_read_packets");
    return count.is_none()?count:builtin("int")(count);
}
// The video at `file` of a run that ended early, finished in place as a completed run's is, with
// the audio cut to the video's length, and the user told where it is (`count`: its frames, None
// when not known). A failure tells the user the file was left as FFmpeg wrote it, and raises.
void finish_ended(const py::dict&g,const O&self,const std::shared_ptr<WriterResource>&state,const O&file,const O&count) {
    O logger=global(g,"logger"),audio_error=py::none(),finished=py::none();
    try {
        if(!self.attr("audio").is_none()) {
            try {finished=mux_audio(g,self,file,file,true);}
            catch(const py::error_already_set&e) {
                if(!e.matches(PyExc_Exception))throw;
                GraphHandledException handled(e);
                logger.attr("warning")("Save Video could not add the audio to the video of a run that ended early",py::arg("exc_info")=e.value());
                audio_error=e.value();
            }
        }
        const bool audio=!finished.is_none();
        if(!audio)finished=finish_video(g,self,file,file,true);
        if(!finished.is_none())finished.attr("commit")();
        O frames=count.is_none()?O(py::str("the frames"))
            :O(py::str(equal(count,py::int_(1))?"the {} frame":"the {} frames").attr("format")(count));
        O sound=py::str("");
        if(audio)sound=py::str(", with the audio cut to the video's length");
        else if(!audio_error.is_none())sound=py::str(", without the audio, which could not be added ({})").attr("format")(audio_error);
        tell(g,state,py::str("Save Video saved {} rendered before the run ended as {}{}.").attr("format")(frames,file,sound));
    } catch(const py::error_already_set&e) {
        if(!e.matches(PyExc_Exception))throw;
        GraphHandledException handled(e);
        O sound=audio_error.is_none()?O(py::str("")):O(py::str(", without the audio"));
        tell(g,state,py::str("Save Video could not finish the video rendered before the run ended ({}): it was left as FFmpeg wrote it{} at {}.").attr("format")(e.value(),sound,file));
        throw;
    }
}
// The chain's cleanup, which runs whatever ended the run. A run that ended before Save Video's
// close (another node failed, a frame's write failed, Stop) keeps the video rendered so far:
// FFmpeg gets its end of input and closes its file, which is finished (finish_ended) under the
// name FFmpeg wrote it under, so it never replaces a file that was at the path before the run.
// A file that is empty, or that ffprobe shows to hold no frame, is removed. An error ending
// FFmpeg (a dead encoder's pipe that still held bytes, a refused termination) is raised after
// the finishing of what it wrote.
void writer_end(const py::dict&g,const O&self) {
    auto state=resource(self);
    if(state->completed || state->ended)return;
    state->ended=true;
    std::exception_ptr ending,finishing;
    try {state->abort();}
    catch(...) {ending=std::current_exception();}
    O file=state->file,os=global(g,"os"),logger=global(g,"logger");
    try {
        if(!file.is_none() && truth(os.attr("path").attr("exists")(file))) {
            if(equal(os.attr("path").attr("getsize")(file),py::int_(0)))os.attr("remove")(file);
            else {
                // A count ffprobe cannot give (no ffprobe beside a user's FFmpeg, a file it
                // cannot read) leaves the video to be finished all the same.
                O count=py::none();
                try {count=video_frames(g,self,file);}
                catch(const py::error_already_set&e) {
                    if(!e.matches(PyExc_Exception))throw;
                    GraphHandledException handled(e);
                    logger.attr("warning")(fmt("Could not count the frames of {}",file),py::arg("exc_info")=e.value());
                }
                if(equal(count,py::int_(0)))os.attr("remove")(file);
                else finish_ended(g,self,state,file,count);
            }
        }
    } catch(...) {finishing=std::current_exception();}
    release_claim(state);
    if(ending)std::rethrow_exception(ending);
    if(finishing)std::rethrow_exception(finishing);
}
void writer_close(const py::dict&g,const O&self) {
    auto state=resource(self);
    if(state->completed || state->aborted)return; // Completion/mux occurs once; an ended run's video is writer_end's.
    O path=self.attr("save_path"),os=global(g,"os"),finished=py::none();
    // FFmpeg's file: the name writer_open claimed, or the path for a caller-supplied process.
    O file=state->file.is_none()?O(path):state->file;
    bool encoded=false; // FFmpeg wrote the whole video: a later failure keeps its file.
    const char*stage="encode"; // then "audio", "video" (finish_video) and "commit"
    try {
        if(!self.attr("out").is_none()) {
            if(!self.attr("out").attr("stdin").is_none()) {
                // Closing flushes the last buffered frames into the pipe.
                try {self.attr("out").attr("stdin").attr("close")();}
                catch(const py::error_already_set&e) {raise_if_encoder_stopped(self,e);throw;}
            }
            // A non-zero exit fails the run before the audio mux, where upstream leaves it
            // unchecked. After a zero exit, anything FFmpeg
            // printed is logged.
            O code=self.attr("out").attr("wait")();
            if(!equal(code,py::int_(0)))fail(PyExc_RuntimeError,encoder_stopped(self,code).c_str());
            O message=state->log.text();
            if(truth(message))global(g,"logger").attr("warning")(fmt("FFmpeg: {}",message));
            encoded=true;
        }
        // The finished video replaces the file at the path at once (a writer given no frame has
        // none); a path whose rename is refused keeps it beside (keep_refused). The run is then
        // complete, and FFmpeg's file, when it has another name, goes (drop_encode).
        if(encoded) {
            stage="audio";finished=mux_audio(g,self,file,path,false);
            stage="video";if(finished.is_none())finished=finish_video(g,self,file,path);
            O kept=path;
            if(!finished.is_none()) {
                stage="commit";
                if(!equal(file,path) && claimed_by_another(g,path,file))
                    kept=keep_refused(g,state,finished,file,path,py::str("because another Save Video node is writing it"));
                else {
                    try {finished.attr("commit_or_keep")();}
                    catch(const py::error_already_set&e) {
                        if(!e.matches(PyExc_OSError))throw;
                        GraphHandledException handled(e);
                        global(g,"logger").attr("warning")(fmt("Could not replace {}",path),py::arg("exc_info")=e.value());
                        // The rename's access refusal (EACCES, a PermissionError) is a file held open: one the
                        // path's check refuses (a folder, a read-only file) failed before the encode. Any other
                        // error is told as the system gives it.
                        kept=keep_refused(g,state,finished,file,path,e.matches(PyExc_PermissionError)
                            ?O(py::str("because another program has it open")):O(py::str("({})").attr("format")(e.value())));
                    }
                }
            }
            state->completed=true;
            release_claim(state);
            drop_encode(g,state,file,kept);
            return;
        }
    } catch(const py::error_already_set&e) {
        GraphHandledException handled(e);
        // After FFmpeg exited 0, the encode outlives the failure: a failed audio mux keeps the
        // video without audio beside the path, a failed copy pass FFmpeg's file where it is, any
        // other failed commit the finished video where it is.
        if(encoded && !state->completed) {
            const bool committing=std::string(stage)=="commit";
            O source=committing?O(finished.attr("temp")):file;
            if(truth(os.attr("path").attr("exists")(source))) {
                if(committing)keep_encode(g,state,finished,source,path,nullptr,"The finished video was kept as {}.",e);
                if(std::string(stage)=="audio") {
                    // The video alone is finished in place first (a fragmented MP4 or MOV gets
                    // its index in front); if that fails too, it is kept as FFmpeg wrote it.
                    try {
                        O alone=finish_video(g,self,file,file);
                        if(!alone.is_none())alone.attr("commit")();
                    } catch(const py::error_already_set&f) {
                        if(!f.matches(PyExc_Exception))throw;
                        GraphHandledException unfinished(f);
                        global(g,"logger").attr("warning")("Save Video could not finish the encoded video without audio",py::arg("exc_info")=f.value());
                    }
                    keep_encode(g,state,py::none(),source,path,".no-audio","The encoded video was kept without audio as {}.",e);
                }
                keep_encode(g,state,py::none(),source,path,nullptr,"The encoded video was kept as {}.",e);
            }
        }
        // Otherwise FFmpeg's file stays for the chain's cleanup (writer_end), which finishes it.
        throw;
    }
    state->completed=true;
}

// Save Video's FFmpeg output options, writing `filename`, and its global options: the
// container's and encoder's, then Advanced mode's Additional parameters, "-key value" an
// option and a lone "-flag" a global option; a key Save Video sets itself raises. `preset`
// is FFmpeg's value of the encoder's preset or profile and `crf` of its quality level. A run
// of one chosen frame reads them too (save_video.py frame_collector).
py::tuple output_options(const py::dict&g,const O&filename,const O&container,const O&encoder,const O&preset,const O&crf,
    const O&fps,const O&simplicity,O additional) {
    py::dict params=dict({{"filename",filename},{"format",container.attr("muxer")},{"pix_fmt",py::str("yuv420p")},{"r",fps},{"movflags",py::str("faststart")}});
    O allowed=py::tuple();
    if(graphpy::contains(container.attr("encoders"),encoder)) {
        params["vcodec"]=encoder.attr("value");
        allowed=global(g,"PARAMETERS")[encoder];
        if(graphpy::contains(allowed,py::str("preset")))params["preset"]=preset;
        if(graphpy::contains(allowed,py::str("crf")))params["crf"]=crf;
        // Plain -profile would also apply to audio, which FFmpeg calls ambiguous.
        if(graphpy::contains(allowed,py::str("profile")))params["profile:v"]=preset;
        // Without -b:v 0, NVENC's default 2 Mb/s target would hold back the constant quality.
        if(graphpy::contains(allowed,py::str("cq"))) {params["rc"]="vbr";params["cq"]=crf;params["b:v"]=0;}
    }
    py::list globals;
    if(equal(simplicity,member(g,"Simplicity","ADVANCED")) && !additional.is_none()) {
        additional=add(py::str(" "),py::str(" ").attr("join")(additional.attr("split")()));
        O all=additional.attr("split")(" -");
        O values=all[py::slice(py::int_(1),py::none(),py::none())];
        for(py::handle ph:values) {
            O parameter=py::reinterpret_borrow<O>(ph),key=parameter,value=py::none();
            O pieces=parameter.attr("split")(" ");
            if(py::len(pieces)==2) {key=pieces[py::int_(0)];value=pieces[py::int_(1)];}
            if(!value.is_none()) {
                for(const char*blocked: {"filename","vcodec","crf","preset","c:"}) {
                    if(!truth(key.attr("startswith")(blocked)))params[key]=value;
                    else graphpy::raise(PyExc_ValueError,fmt("Duplicate parameter: -{}",parameter));
                }
                for(py::handle name:allowed)
                    if(truth(key.attr("startswith")(name)))graphpy::raise(PyExc_ValueError,fmt("Duplicate parameter: -{}",parameter));
            } else globals.append(fmt("-{}",parameter));
        }
    }
    return py::make_tuple(params,globals);
}

O save_video(const py::dict&g,const O&context,O unused,const O&directory,const O&name,const O&simplicity,
    O container,O encoder,O preset,O crf,O additional,const O&simple,const O&quality,const O&fps,O audio,const O&audio_settings,
    const O&settings) {
    (void)unused;
    if(equal(simplicity,member(g,"Simplicity","SIMPLE"))) {
        O settings=global(g,"get_simple_format")(simple,quality);
        container=settings[py::int_(0)];encoder=settings[py::int_(1)];preset=settings[py::int_(2)].attr("value");crf=settings[py::int_(3)];
    }
    if(equal(container,member(g,"VideoFormat","GIF")))audio=py::none();
    // A copy cannot cut the audio at a Range's In > 0 (mux_audio): refused before anything
    // is written or FFmpeg starts. Audio from the file's start (Frames All, a Range from
    // frame 0, as old chains' Use limit) copies.
    if(!audio.is_none() && equal(audio_settings,member(g,"AudioSettings","COPY")) && cmp(audio_start(audio),py::int_(0),Py_GT))
        fail(PyExc_ValueError,"Copy cannot cut the audio exactly at a Range that starts after frame 0; choose Auto (re-encodes it) or Transcode.");
    O filename=py::str("{}.{}").attr("format")(name,container.attr("ext"));
    O path=div(directory,filename).attr("resolve")();
    path.attr("parent").attr("mkdir")(py::arg("parents")=true,py::arg("exist_ok")=true);
    // FFmpeg writes the path itself when it is free, else a free name beside it (writer_open),
    // which the finished video replaces the path from at a successful close (writer_close).
    // The target is the path's check before the encode.
    O target=global(g,"atomic_target")(builtin("str")(path));
    // A file the rename cannot replace fails now, not after the encode; one Load Video's Preview
    // holds open says so, as nothing else in the error tells it is this chain's own input.
    try {target.attr("check")();}
    catch(const py::error_already_set&e) {
        if(!e.matches(PyExc_PermissionError) ||
           !truth(py::module_::import("nodes.impl.video").attr("previewed")(builtin("str")(path))))throw;
        O text=py::str("{} It is the video this chain reads with Load Video: save under another name.").attr("format")(e.value());
        py::error_already_set original=e;
        py::raise_from(original,PyExc_PermissionError,text.cast<std::string>().c_str());
        throw py::error_already_set();
    }
    py::tuple options=output_options(g,builtin("str")(path),container,encoder,preset,crf,fps,simplicity,additional);
    py::dict params=options[0].cast<py::dict>();
    py::list globals=options[1].cast<py::list>();
    // An MP4 or MOV is written fragmented, so that the file plays as far as it got whenever the
    // encode stops; the pass that finishes it (the audio mux, else finish_video's copy) gives
    // it faststart. A user's own -movflags stays in the encode pass, which then has no such pass.
    const bool faststart=equal(params["movflags"],py::str("faststart"))
        && graphpy::contains(py::make_tuple(member(g,"VideoFormat","MP4"),member(g,"VideoFormat","MOV")),container);
    if(faststart)params["movflags"]="frag_keyframe+empty_moov";
    O writer=global(g,"Writer")(py::arg("container")=container,py::arg("encoder")=encoder,py::arg("fps")=fps,
        py::arg("audio")=audio,py::arg("audio_settings")=audio_settings,py::arg("save_path")=builtin("str")(path),
        py::arg("output_params")=params,py::arg("global_params")=globals,
        py::arg("ffmpeg_env")=global(g,"FFMpegEnv").attr("get_integrated")(context.attr("storage_dir")),
        py::arg("target")=target,py::arg("settings")=settings,py::arg("faststart")=faststart);
    // The writer holds the context weakly: the context holds the cleanup, which holds the writer.
    resource(writer)->context=py::module_::import("weakref").attr("ref")(context);
    context.attr("add_cleanup")(py::cpp_function([g,writer](){writer_end(g,writer);}));
    O iterate=py::cpp_function([writer](const O&frame){writer.attr("write_frame")(frame);});
    O complete=py::cpp_function([writer](){writer.attr("close")();});
    // The collector carries its writer: Save Video's commit phase writes a
    // prepared frame through it.
    return global(g,"VideoCollector")(py::arg("on_iterate")=iterate,py::arg("on_complete")=complete,py::arg("writer")=writer);
}

// Marks a generator as executing for one call, as CPython's gi_running does.
struct Running {bool&v;explicit Running(bool&b):v(b){v=true;}~Running(){v=false;}};

// Without a format, frames are bgr24 as Load Video read them before its Mode (W x H x 3
// uint8). A format (video.py FrameFormat) gives the pixel format, the scale filter, the
// input options and the bytes of a frame, and turns each frame's bytes into its values.
class FrameIterator {
    py::dict globals_;
    O loader_,format_,process_=py::none(),width_=py::none(),height_=py::none();
    bool started_=false,entered_=false,closed_=false,running_=false;
    void start() {
        started_=true;
        const char*flags="lanczos+accurate_rnd+full_chroma_int+full_chroma_inp+bitexact";
        O output;
        py::dict options;
        if(format_.is_none()) {
            options=dict({{"format",py::str("rawvideo")},{"pix_fmt",py::str("bgr24")},{"sws_flags",py::str(flags)}});
            // The loader's matrix for untagged HD video (loader_init); a loader without one
            // converts as FFmpeg chooses.
            O matrix=py::getattr(loader_,"input_matrix",py::none());
            if(!matrix.is_none())options["vf"]=py::str("scale=in_color_matrix={}:flags={}").attr("format")(matrix,flags);
            output=global(globals_,"ffmpeg").attr("input")(loader_.attr("path"))[py::getattr(loader_,"video_selector",py::str("v:0"))].attr("output");
        } else {
            options=dict({{"format",py::str("rawvideo")},{"pix_fmt",format_.attr("pix_fmt")},{"sws_flags",py::str(flags)}});
            O scale=format_.attr("scale");
            if(!scale.is_none())options["vf"]=py::str("scale={}").attr("format")(scale);
            py::dict input_options=format_.attr("input_options");
            output=call(global(globals_,"ffmpeg").attr("input"),py::make_tuple(loader_.attr("path")),input_options)[py::getattr(loader_,"video_selector",py::str("v:0"))].attr("output");
        }
        // How the loader's file gives its frames (video.py cli_options): at a constant rate
        // for a file without usable timestamps, so FFmpeg never emits at their resolution
        // (90000 for a TS), or as stored. Its filter goes before the scale filter.
        for(auto item:py::dict(loader_.attr("cli_options"))) {
            O key=py::reinterpret_borrow<O>(item.first),value=py::reinterpret_borrow<O>(item.second);
            if(equal(key,py::str("vf")) && options.contains("vf"))value=py::str("{},{}").attr("format")(value,options["vf"]);
            options[key]=value;
        }
        options["loglevel"]="error";
        process_=call(output,py::make_tuple("pipe:"),options)
            .attr("run_async")(py::arg("pipe_stdout")=true,py::arg("pipe_stderr")=false,
                py::arg("cmd")=loader_.attr("ffmpeg_env").attr("ffmpeg"));
        if(!truth(builtin("isinstance")(process_,global(globals_,"subprocess").attr("Popen")))) {PyErr_SetNone(PyExc_AssertionError);throw py::error_already_set();}
        process_.attr("__enter__")();entered_=true;
        if(!truth(builtin("isinstance")(process_.attr("stdout"),global(globals_,"BufferedIOBase")))) {PyErr_SetNone(PyExc_AssertionError);throw py::error_already_set();}
        width_=loader_.attr("metadata").attr("width");
        height_=loader_.attr("metadata").attr("height");
    }
    bool finish(const O&type=py::none(),const O&value=py::none(),const O&trace=py::none()) {
        closed_=true;
        if(!entered_)return false;
        entered_=false;
        try {return truth(process_.attr("__exit__")(type,value,trace));}
        catch(const py::error_already_set&e) {
            // Popen.__exit__ can itself fail while closing a broken pipe. Keep
            // that error, but still reap the child we created before returning.
            GraphHandledException handled(e);
            try {abort_process(process_);}
            catch(const py::error_already_set&cleanup) {
                global(globals_,"logger").attr("warning")("Failed to clean up video reader",py::arg("exc_info")=cleanup.value());
            }
            throw;
        }
    }
public:
    FrameIterator(py::dict g,O loader,O format):globals_(std::move(g)),loader_(std::move(loader)),format_(std::move(format)) {}
    O next() {
        if(running_)fail(PyExc_ValueError,"generator already executing");
        if(closed_)throw py::stop_iteration();
        Running guard(running_);
        try {
            if(!started_)start();
            // The frame is read into a fresh NumPy buffer, which the NumPy pool
            // serves. BufferedReader.readinto fills it as read(size) did: it reads until
            // the frame is full or the pipe ends. It is read in slices of at most 1 MiB:
            // a Windows pipe read asked for a whole large frame costs several times more
            // per byte (a 4K float frame, 100 MB: 454 against 68 ms). Each slice is
            // filled the same way, so a short slice is the end of the pipe.
            O np=global(globals_,"np");
            O size=format_.is_none()?mul(mul(width_,height_),py::int_(3)):O(format_.attr("frame_bytes"));
            O buffer=np.attr("empty")(size,np.attr("uint8"));
            Py_ssize_t read=0;
            {
                O readinto=process_.attr("stdout").attr("readinto");
                O view=steal(PyMemoryView_FromObject(buffer.ptr()));
                const Py_ssize_t total=size.cast<Py_ssize_t>();
                constexpr Py_ssize_t slice_bytes=Py_ssize_t(1)<<20;
                Py_ssize_t wanted=0,got=0;
                do {
                    wanted=std::min(total-read,slice_bytes);
                    O count=readinto(view[py::slice(read,read+wanted,1)]);
                    got=count.is_none()?0:count.cast<Py_ssize_t>();
                    read+=got;
                } while(got==wanted && read<total);
            }
            O count=py::int_(read);
            if(!truth(count)) {
                global(globals_,"logger").attr("debug")("Can't receive frame (stream end?). Exiting ...");
                finish();
                O code=process_.attr("returncode");
                if(!equal(code,py::int_(0)))
                    graphpy::raise(PyExc_RuntimeError,fmt("FFmpeg stopped while Load Video was reading the video (exit code {})",code));
                throw py::stop_iteration();
            }
            py::list shape;shape.append(height_);shape.append(width_);shape.append(py::int_(3));
            // The frame stays immutable, as the view of the read's bytes was: the buffer is
            // read-only, so its view is and cannot be made writeable again.
            buffer.attr("setflags")(py::arg("write")=false);
            // A short read reshapes only the bytes read: today's frombuffer(...).reshape error.
            O data=cmp(count,size,Py_LT)?O(buffer[py::slice(py::none(),count,py::none())]):buffer;
            if(!format_.is_none())return format_.attr("unpack")(data);
            return data.attr("reshape")(shape);
        } catch(const py::error_already_set&e) {
            if(closed_)throw;
            GraphHandledException handled(e);
            if(entered_) {if(finish(e.type(),e.value(),e.trace()?e.trace():O(py::none())))throw py::stop_iteration();}
            else {closed_=true;if(!process_.is_none())abort_process(process_);}
            throw;
        }
    }
    void close() {
        if(running_)fail(PyExc_ValueError,"generator already executing");
        if(closed_)return;
        Running guard(running_);
        closed_=true;entered_=false;
        if(!process_.is_none())abort_process(process_);
    }
    ~FrameIterator() {
        if(!Py_IsInitialized())return;
        try {close();}
        catch(py::error_already_set&e) {e.discard_as_unraisable("video reader owned-process cleanup");}
        catch(...) {}
    }
};

// Yields (frame, index, Y, U, V) from the loader's stream_items (video.py): frames
// start..stop - 1 (to the end with stop None, and as a slice: End is an upper bound, as
// the old Limit was), each with its number in the video. A Range (`last`, its End, not
// None) fails at its first item when Start is after End, and when the video ends before
// Start (stream_items' own error where it starts at Start; here where context frames come
// first).
// `ready`, not None, is a one-frame Range's frame already decoded (the Preview's),
// yielded without a read.
class IndexedFrames {
    O loader_,start_,stop_,first_,last_,ready_,iterator_=py::none(),index_;
    bool closed_=false,running_=false;
    void finish() {
        if(closed_)return;
        closed_=true;
        if(!iterator_.is_none() && py::hasattr(iterator_,"close"))iterator_.attr("close")();
    }
public:
    IndexedFrames(O loader,O start,O stop,O first,O last,O ready)
        :loader_(std::move(loader)),start_(std::move(start)),stop_(std::move(stop)),first_(std::move(first)),
         last_(std::move(last)),ready_(std::move(ready)),index_(start_) {}
    void close() {
        if(running_)fail(PyExc_ValueError,"generator already executing");
        // CPython 3.14.8 gen_close: the original supplier is suspended at a yield
        // outside any try block, so close() marks it finished and then clears its
        // frame, releasing the reader, whose finalizer runs its cleanup (errors
        // unraisable). A re-entry from that cleanup finds the supplier finished.
        if(closed_)return;
        closed_=true;
        iterator_=py::none();
    }
    O next() {
        if(running_)fail(PyExc_ValueError,"generator already executing");
        if(closed_)throw py::stop_iteration();
        Running guard(running_);
        try {
            if(iterator_.is_none()) {
                if(!last_.is_none() && cmp(first_,last_,Py_GT))
                    graphpy::raise(PyExc_ValueError,py::str("Start (frame {}) is after End (frame {}).").attr("format")(first_,last_));
                iterator_=builtin("iter")(ready_.is_none()
                    ?O(loader_.attr("stream_items")(start_,stop_))
                    :O(py::make_tuple(py::make_tuple(ready_,py::none(),py::none(),py::none()))));
            }
            O item;
            try {item=builtin("next")(iterator_);}
            catch(const py::error_already_set&e) {
                // The context frames before Start were the video's last: video.py's past-the-end
                // error for In.
                if(e.matches(PyExc_StopIteration) && !last_.is_none() && cmp(index_,first_,Py_LE))
                    graphpy::raise(PyExc_ValueError,py::str("frame {} is past the end (the video has {} frames)").attr("format")(first_,index_));
                throw;
            }
            O result=py::make_tuple(item[py::int_(0)],index_,item[py::int_(1)],item[py::int_(2)],item[py::int_(3)]);
            index_=add(index_,py::int_(1));
            return result;
        } catch(const py::error_already_set&e) {
            GraphHandledException handled(e);finish();throw;
        }
    }
    ~IndexedFrames() {
        if(!Py_IsInitialized())return;
        try {close();}
        catch(py::error_already_set&e) {e.discard_as_unraisable("video indexed iterator cleanup");}
        catch(...) {}
    }
};

// `settings` (video.py ReadSettings) carries Load Video's Mode, RGB precision and colour
// choices; the generator's metadata, a LoadedVideo, gives the node's item types and
// Colour outputs. `ranged`: Frames is Range, the frames `first`..`last` (Start..End, both
// included; End past the end reads to the end), else All; `seek`: the Preview's frame.
// Returns the generator, the video's directory and name, its FPS and audio stream, the
// Preview and the Frame Count. A Range that fails (Start after End or past the end) fails
// at its first item, so the node still reports its Preview and Frame Count, by which the
// seek bar sets the Range again.
O load_video(const py::dict&g,const O&context,const O&path,const O&ranged,const O&first,const O&last,const O&seek,const O&settings) {
    O parts=global(g,"split_file_path")(path);
    O loader=global(g,"VideoLoader")(path,global(g,"FFMpegEnv").attr("get_integrated")(context.attr("storage_dir")),settings);
    O fps=loader.attr("metadata").attr("fps");
    // Exact where PyAV reads the file, else the probe's estimate, which the CLI's
    // renumbered frames can pass or fall short of (video.py frame_count).
    O count=loader.attr("frame_count")();
    const bool exact_count=!loader.attr("exact_frame_count")().is_none();
    // A Seek past the end (the node's video changed to a shorter one) shows the last frame.
    O shown=builtin("max")(py::int_(0),builtin("min")(seek,sub(count,py::int_(1))));
    O preview=global(g,"load_preview")(context.attr("node_id"),loader,shown);
    O none=py::none(),base=py::int_(0),stop=none,checked=none,chosen=none,ready=none,length=count,audio;
    if(truth(ranged)) {
        base=first;stop=add(last,py::int_(1));checked=last;
        // An estimate cannot bound the requested range: the CLI can yield more
        // frames. IndexedFrames still stops at actual EOF.
        O read_last=exact_count?builtin("min")(last,sub(count,py::int_(1))):last;
        length=builtin("max")(py::int_(0),sub(add(read_last,py::int_(1)),first));
        // The audio of the frames read, so the mux copies no more of it: from the first
        // frame's time to the end of the last (video.py range_audio_stream). An End past an
        // estimated count (no exact_frame_count) cuts it at End, as the CLI's frames can
        // pass the estimate (audio past the end is not there to copy); an End within the
        // count reads to End either way.
        audio=loader.attr("range_audio_stream")(first,length);
        // The Range's own rate: its frames' times from its first (video.py range_rate).
        fps=loader.attr("range_rate")(first,length);
        if(equal(first,last)) {
            chosen=first;
            // The frame of a one-frame run is decoded once when the Preview shows it as the
            // run reads it (Mode RGB, float RGB, the same colour choices).
            if(equal(first,shown) && O(settings.attr("mode")).is(member(g,"VideoMode","RGB"))) {
                py::list formats;formats.append(loader.attr("preview_format")());
                if(equal(loader.attr("formats"),formats))ready=preview;
            }
        }
    } else audio=loader.attr("get_audio_stream")();
    O supplier=py::cpp_function([loader,context,base,stop,first,checked,ready](){
        auto it=std::make_shared<IndexedFrames>(loader,base,stop,first,checked,ready);
        context.attr("add_cleanup")(py::cpp_function([it](){it->close();}));
        return py::cast(it);
    });
    // The context frames around a Range (api/iter.py Generator.context): up to `before`
    // frames before Start and `after` after End. Only exact counts bound lookahead;
    // otherwise actual EOF clips it. All reads every frame: none.
    O around=py::cpp_function([loader,context,ranged,base,stop,first,checked,count,exact_count](const O&before,const O&after){
        O b=py::int_(0),a=py::int_(0),start=base,end=stop;
        if(truth(ranged)) {
            b=builtin("max")(py::int_(0),builtin("min")(before,first));
            a=exact_count?builtin("max")(py::int_(0),builtin("min")(after,sub(sub(count,py::int_(1)),checked))):after;
            start=sub(first,b);end=add(stop,a);
        }
        auto it=std::make_shared<IndexedFrames>(loader,start,end,first,checked,py::none());
        context.attr("add_cleanup")(py::cpp_function([it](){it->close();}));
        return py::make_tuple(py::cast(it),b,a);
    });
    O metadata=global(g,"LoadedVideo")(loader.attr("metadata"),settings.attr("mode"),loader.attr("colour"));
    O generator=global(g,"Generator").attr("from_iter")(py::arg("supplier")=supplier,py::arg("expected_length")=length)
        .attr("with_metadata")(metadata).attr("with_range")(base,chosen,around);
    generator.attr("length_is_exact")=py::bool_(exact_count);
    // The run's warning when the frames end early (load_video.py shortfall), by the header's count of the track.
    generator.attr("shortfall")=global(g,"shortfall")(path.attr("name"),ranged,py::bool_(exact_count),length,
        loader.attr("header_frame_count")());
    generator.attr("source_paths")=py::tuple(); // Frames come from the FFmpeg pipe.
    return py::make_tuple(generator,parts[py::int_(0)],parts[py::int_(1)],fps,audio,preview,count);
}
} // namespace

void cn_bind_video_io(pybind11::module_&m) {
    py::class_<WriterResource,std::shared_ptr<WriterResource>>(m,"_VideoWriterResource").def("abort",&WriterResource::abort)
        .def_readwrite("end_seconds",&WriterResource::end_seconds);
    py::class_<FrameIterator,std::shared_ptr<FrameIterator>>(m,"_VideoFrames")
        .def("__iter__",[](const std::shared_ptr<FrameIterator>&s){return s;})
        .def("__next__",&FrameIterator::next).def("close",&FrameIterator::close);
    py::class_<IndexedFrames,std::shared_ptr<IndexedFrames>>(m,"_VideoIndexedFrames")
        .def("__iter__",[](const std::shared_ptr<IndexedFrames>&s){return s;})
        .def("__next__",&IndexedFrames::next).def("close",&IndexedFrames::close);
    m.def("video_metadata",&metadata);m.def("video_loader_init",&loader_init);m.def("video_audio_stream",&audio_stream,py::arg("globals"),py::arg("loader"),py::arg("duration")=py::none());
    m.def("video_probe",[](const py::dict&g,const O&path,const O&ffprobe,const py::kwargs&options){return probe_file(g,path,ffprobe,options);});
    m.def("video_stream_frames",[](const py::dict&g,const O&loader,const O&format){return std::make_shared<FrameIterator>(g,loader,format);},
        py::arg("globals"),py::arg("loader"),py::arg("format")=py::none());
    m.def("video_container_encoders",&container_encoders);m.def("video_encoder_formats",&encoder_formats);
    m.def("video_simple_format",&simple_format);m.def("video_writer_start",&writer_start);m.def("video_writer_frame",&writer_frame);
    m.def("video_writer_close",&writer_close);m.def("video_claim_file",&claim_file);
    m.def("video_writer_check",&writer_check);m.def("video_output_options",&output_options);
    m.def("video_load",&load_video);m.def("video_save",&save_video);
}
