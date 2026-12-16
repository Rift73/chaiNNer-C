/* C17 adaptation of OpenCV 5.0.0 K-means++ for chaiNNer's palette contract.
 * Original authors/license: see chainner_native.LICENSE.txt (OpenCV notices).
 * Reference: modules/core/src/kmeans.cpp, norm.dispatch.cpp (normL2Sqr_, the
 * baseline build) and sum.simd.hpp (sum64f), core/operations.hpp.
 * Unlike the original wrapper, each invocation owns its random state. Parallel
 * tasks only write independent distance/label rows; reductions retain order.
 */
#include "parallel.h"
#include "run_kernels.h"
#include <float.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

static uint32_t random_u32(uint64_t *state) {
    *state = (uint64_t)(uint32_t)*state * UINT32_C(4164903690) +
             (uint32_t)(*state >> 32);
    return (uint32_t)*state;
}

static double random_f64(uint64_t *state) {
    uint64_t high = random_u32(state);
    uint64_t bits = (high << 32) | random_u32(state);
    return (double)bits * 5.4210108624275221700372640043497e-20;
}

/* Match the baseline SSE2 norm of OpenCV's nondispatched norm.dispatch.cpp.
 * Image channels ordinarily number 1, 3 or 4. Wider helper arrays still retain
 * the four-vector accumulation/reduction order, including the scalar tail.
 */
static float distance(const float *a, const float *b, size_t channels) {
    if (channels < 16) {
        /* No full block: the lanes and their sum are +0, which leaves the first square
           unchanged, so the tail alone gives the same float. */
        float result = 0.0f;
        for (size_t c = 0; c < channels; ++c) {
            float delta = a[c] - b[c];
            result += delta * delta;
        }
        return result;
    }
    float sums[4][4] = {{0}};
    size_t c = 0;
    for (; channels - c >= 16; c += 16) {
        for (size_t group = 0; group < 4; ++group)
            for (size_t lane = 0; lane < 4; ++lane) {
                float delta = a[c + group * 4 + lane] - b[c + group * 4 + lane];
                sums[group][lane] += delta * delta;
            }
    }
    float lanes[4];
    for (size_t lane = 0; lane < 4; ++lane)
        lanes[lane] = ((sums[0][lane] + sums[1][lane]) + sums[2][lane]) + sums[3][lane];
    float result = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    for (; c < channels; ++c) {
        float delta = a[c] - b[c];
        result += delta * delta;
    }
    return result;
}

typedef struct {
    const float *data, *centers, *previous;
    /* Below 16 channels: the centers by channel, colors rounded up to eight (padded with 0). */
    const float *transposed;
    float *next;
    double *distances;
    int *labels;
    size_t channels, colors, padded_colors, candidate;
    size_t candidates[3];
    float *outputs[3], *groups[3];
    int only_distance;
} kmeans_job;

static void seed_distances(void *opaque, size_t begin, size_t end) {
    kmeans_job *j = opaque;
    const float *center = j->data + j->candidate * j->channels;
    for (size_t i = begin; i < end; ++i) {
        float d = distance(j->data + i * j->channels, center, j->channels);
        /* std::min(d, previous) keeps d for an unordered comparison. */
        j->next[i] = j->previous && j->previous[i] < d ? j->previous[i] : d;
    }
}

/* Three candidate centers against the same previous distances in one pass. */
static void seed_distances3(void *opaque, size_t begin, size_t end) {
    kmeans_job *j = opaque;
    const float *center0 = j->data + j->candidates[0] * j->channels;
    const float *center1 = j->data + j->candidates[1] * j->channels;
    const float *center2 = j->data + j->candidates[2] * j->channels;
    if (j->channels == 3) {
        /* distance() for three channels, unrolled. */
        const float c0[3] = {center0[0], center0[1], center0[2]};
        const float c1[3] = {center1[0], center1[1], center1[2]};
        const float c2[3] = {center2[0], center2[1], center2[2]};
        for (size_t i = begin; i < end; ++i) {
            const float *point = j->data + i * 3;
            float previous = j->previous[i];
            float x = point[0], y = point[1], z = point[2];
            float a0 = x - c0[0], b0 = y - c0[1], e0 = z - c0[2];
            float a1 = x - c1[0], b1 = y - c1[1], e1 = z - c1[2];
            float a2 = x - c2[0], b2 = y - c2[1], e2 = z - c2[2];
            float d0 = ((0.0f + a0 * a0) + b0 * b0) + e0 * e0;
            float d1 = ((0.0f + a1 * a1) + b1 * b1) + e1 * e1;
            float d2 = ((0.0f + a2 * a2) + b2 * b2) + e2 * e2;
            j->outputs[0][i] = previous < d0 ? previous : d0;
            j->outputs[1][i] = previous < d1 ? previous : d1;
            j->outputs[2][i] = previous < d2 ? previous : d2;
        }
        return;
    }
    for (size_t i = begin; i < end; ++i) {
        const float *point = j->data + i * j->channels;
        float previous = j->previous[i];
        float d0 = distance(point, center0, j->channels);
        float d1 = distance(point, center1, j->channels);
        float d2 = distance(point, center2, j->channels);
        j->outputs[0][i] = previous < d0 ? previous : d0;
        j->outputs[1][i] = previous < d1 ? previous : d1;
        j->outputs[2][i] = previous < d2 ? previous : d2;
    }
}

/* seed_distances3 over groups of eight pixels [begin, end), then the float sum of the
   eight distances of each candidate in each group, as the serial sum below adds them
   (left to right). */
static void group_sums(void *opaque, size_t begin, size_t end) {
    kmeans_job *j = opaque;
    seed_distances3(opaque, begin * 8, end * 8);
    for (size_t g = begin; g < end; ++g)
        for (size_t t = 0; t < 3; ++t) {
            const float *c = j->outputs[t] + g * 8;
            j->groups[t][g] = ((((((c[0] + c[1]) + c[2]) + c[3]) + c[4]) + c[5]) + c[6]) + c[7];
        }
}

static void assign_distances(void *opaque, size_t begin, size_t end) {
    kmeans_job *j = opaque;
    for (size_t i = begin; i < end; ++i) {
        const float *point = j->data + i * j->channels;
        if (j->only_distance) {
            j->distances[i] = distance(point,
                j->centers + (size_t)j->labels[i] * j->channels, j->channels);
            continue;
        }
        double best = DBL_MAX;
        int label = 0;
        if (j->channels < 16) {
            /* distance()'s tail for eight centers side by side, then the same ordered
               comparisons. */
            for (size_t first = 0; first < j->colors; first += 8) {
                float d[8] = {0};
                for (size_t c = 0; c < j->channels; ++c) {
                    const float *column = j->transposed + c * j->padded_colors + first;
                    for (size_t k = 0; k < 8; ++k) {
                        float delta = point[c] - column[k];
                        d[k] += delta * delta;
                    }
                }
                size_t count = j->colors - first < 8 ? j->colors - first : 8;
                for (size_t k = 0; k < count; ++k)
                    if (best > d[k]) { best = d[k]; label = (int)(first + k); }
            }
        } else {
            for (size_t k = 0; k < j->colors; ++k) {
                double d = distance(point, j->centers + k * j->channels, j->channels);
                if (best > d) { best = d; label = (int)k; }
            }
        }
        j->distances[i] = best;
        j->labels[i] = label;
    }
}

static cn_status initialize_centers(kmeans_job *job, size_t pixels, uint64_t *rng,
                                    float *centers, float *scratch, size_t *seeds) {
    float *buffers[4] = {scratch, scratch + pixels, scratch + pixels * 2, scratch + pixels * 3};
    float *dist = buffers[0];
    for (int t = 0; t < 3; ++t) job->groups[t] = scratch + pixels * 4 + (size_t)t * (pixels / 8);
    seeds[0] = random_u32(rng) % pixels;
    job->candidate = seeds[0]; job->previous = NULL; job->next = dist;
    cn_status status = cn_parallel_for(pixels, 4096, seed_distances, job);
    if (status != CN_OK) return status;
    double total = 0;
    for (size_t i = 0; i < pixels; ++i) total += dist[i];
    for (size_t k = 1; k < job->colors; ++k) {
        double best_sum = DBL_MAX;
        size_t best_center = SIZE_MAX, best_trial = 0;
        /* The three draws and their searches depend only on dist: run the three
           sequential subtraction chains side by side, each exactly as alone. */
        double p[3];
        for (int t = 0; t < 3; ++t) p[t] = random_f64(rng) * total;
        size_t chosen[3] = {pixels - 1, pixels - 1, pixels - 1};
        int unfinished = 3, found[3] = {0, 0, 0};
        /* The distances are never negative, so a chain at or below zero after a block
           crossed zero inside it: the block is then redone one subtraction at a time. */
        for (size_t i = 0, limit = pixels - 1; unfinished && i < limit;) {
            size_t block_end = limit - i > 16 ? i + 16 : limit;
            double q[3] = {p[0], p[1], p[2]};
            for (size_t m = i; m < block_end; ++m) {
                double d = dist[m];
                q[0] -= d; q[1] -= d; q[2] -= d;
            }
            for (int t = 0; t < 3; ++t) {
                if (found[t]) continue;
                if (q[t] <= 0) {
                    double r = p[t];
                    for (size_t m = i;; ++m) {
                        r -= dist[m];
                        if (r <= 0) { chosen[t] = m; break; }
                    }
                    found[t] = 1; --unfinished;
                } else p[t] = q[t];
            }
            i = block_end;
        }
        for (int t = 0; t < 3; ++t) {
            job->candidates[t] = chosen[t]; job->outputs[t] = buffers[1 + t];
        }
        job->previous = dist;
        status = cn_parallel_for(pixels / 8, 512, group_sums, job);
        if (status != CN_OK) return status;
        seed_distances3(job, pixels / 8 * 8, pixels);
        /* CV_ENABLE_UNROLLED: eight float distances add in float, left to
           right (/fp:precise), before each widening into the double sum. The three
           sums run side by side, each in its own order. */
        double sums[3] = {0, 0, 0};
        for (size_t g = 0; g < pixels / 8; ++g) {
            sums[0] += (double)job->groups[0][g];
            sums[1] += (double)job->groups[1][g];
            sums[2] += (double)job->groups[2][g];
        }
        for (size_t i = pixels / 8 * 8; i < pixels; ++i)
            for (int t = 0; t < 3; ++t) sums[t] += buffers[1 + t][i];
        for (int t = 0; t < 3; ++t) {
            double sum = sums[t];
            if (sum < best_sum) {
                best_sum = sum; best_center = chosen[t]; best_trial = (size_t)t;
            }
        }
        if (best_center == SIZE_MAX) return CN_KMEANS_NO_CONVERGENCE;
        seeds[k] = best_center; total = best_sum;
        float *swap = buffers[0]; buffers[0] = buffers[1 + best_trial]; buffers[1 + best_trial] = swap;
        dist = buffers[0];
    }
    for (size_t k = 0; k < job->colors; ++k)
        memcpy(centers + k * job->channels, job->data + seeds[k] * job->channels,
               job->channels * sizeof(float));
    return CN_OK;
}

CN_EXPORT cn_status cn_palette_kmeans(const float *data, float *out,
                                      size_t pixels, size_t channels, size_t colors) {
    if (!data || !out || !pixels || !channels || !colors || colors > pixels)
        return CN_INVALID_ARGUMENT;
    if (pixels > INT_MAX || channels > INT_MAX || colors > INT_MAX ||
        channels > SIZE_MAX / sizeof(float) ||
        pixels > SIZE_MAX / sizeof(float) / channels ||
        colors > SIZE_MAX / sizeof(float) / channels / 2 ||
        pixels > SIZE_MAX / sizeof(float) / 5 ||
        pixels > SIZE_MAX / sizeof(double) || pixels > SIZE_MAX / sizeof(int) ||
        colors > SIZE_MAX / sizeof(size_t)) return CN_SIZE_OVERFLOW;
    size_t center_values = colors * channels;
    float *storage = malloc(center_values * 2 * sizeof(float));
    float *scratch = malloc(pixels * 5 * sizeof(float));
    float *temp = malloc(channels * sizeof(float));
    double *distances = malloc(pixels * sizeof(double));
    int *labels = malloc(pixels * sizeof(int));
    int *counts = malloc(colors * sizeof(int));
    size_t *seeds = malloc(colors * sizeof(size_t));
    size_t padded_colors = (colors + 7) / 8 * 8;
    float *transposed = channels < 16 ? calloc(channels * padded_colors, sizeof(float)) : NULL;
    cn_status status = CN_ALLOCATION_FAILED;
    if (!storage || !scratch || !temp || !distances || !labels || !counts || !seeds ||
        (channels < 16 && !transposed))
        goto cleanup;
    float *centers = storage, *old = storage + center_values;
    uint64_t rng = UINT64_C(0xffffffff);
    double best_compactness = DBL_MAX;
    kmeans_job job = {0};
    job.data = data; job.channels = channels; job.colors = colors;
    job.labels = labels; job.distances = distances;
    job.transposed = transposed; job.padded_colors = padded_colors;
    int attempts = colors == 1 ? 1 : 10;
    int iterations = colors == 1 ? 2 : 10;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        double compactness = 0;
        for (int iteration = 0;;) {
            double max_shift = iteration == 0 ? DBL_MAX : 0;
            float *swap = centers; centers = old; old = swap;
            if (!iteration) {
                status = initialize_centers(&job, pixels, &rng, centers, scratch, seeds);
                if (status != CN_OK) goto cleanup;
            } else {
                memset(centers, 0, center_values * sizeof(float));
                memset(counts, 0, colors * sizeof(int));
                /* Row order is part of the installed float32 centroid contract. */
                for (size_t i = 0; i < pixels; ++i) {
                    size_t k = (size_t)labels[i];
                    for (size_t c = 0; c < channels; ++c)
                        centers[k * channels + c] += data[i * channels + c];
                    ++counts[k];
                }
                for (size_t k = 0; k < colors; ++k) {
                    if (counts[k]) continue;
                    size_t largest = 0;
                    for (size_t l = 1; l < colors; ++l)
                        if (counts[largest] < counts[l]) largest = l;
                    float scale = 1.0f / (float)counts[largest];
                    for (size_t c = 0; c < channels; ++c)
                        temp[c] = centers[largest * channels + c] * scale;
                    double furthest_distance = 0;
                    size_t furthest = SIZE_MAX;
                    for (size_t i = 0; i < pixels; ++i) {
                        if ((size_t)labels[i] != largest) continue;
                        double d = distance(data + i * channels, temp, channels);
                        if (furthest_distance <= d) { furthest_distance = d; furthest = i; }
                    }
                    if (furthest == SIZE_MAX) { status = CN_KMEANS_NO_CONVERGENCE; goto cleanup; }
                    --counts[largest]; ++counts[k]; labels[furthest] = (int)k;
                    for (size_t c = 0; c < channels; ++c) {
                        float v = data[furthest * channels + c];
                        centers[largest * channels + c] -= v;
                        centers[k * channels + c] += v;
                    }
                }
                for (size_t k = 0; k < colors; ++k) {
                    float scale = 1.0f / (float)counts[k];
                    double shift = 0;
                    for (size_t c = 0; c < channels; ++c) {
                        size_t offset = k * channels + c;
                        centers[offset] *= scale;
                        /* The original subtraction rounds to float before widening. */
                        double delta = (double)(centers[offset] - old[offset]);
                        shift += delta * delta;
                    }
                    if (max_shift < shift) max_shift = shift;
                }
            }
            ++iteration;
            job.centers = centers;
            job.only_distance = iteration == iterations || max_shift <= 1.0;
            if (transposed && !job.only_distance)
                for (size_t k = 0; k < colors; ++k)
                    for (size_t c = 0; c < channels; ++c)
                        transposed[c * padded_colors + k] = centers[k * channels + c];
            status = cn_parallel_for(pixels, colors > 16 ? 512 : 4096, assign_distances, &job);
            if (status != CN_OK) goto cleanup;
            if (job.only_distance) {
                size_t i = 0;
                /* cv::sum's double path groups four values before the outer sum. */
                for (; pixels - i >= 4; i += 4)
                    compactness += ((distances[i] + distances[i + 1]) + distances[i + 2]) + distances[i + 3];
                for (; i < pixels; ++i) compactness += distances[i];
                break;
            }
        }
        if (compactness < best_compactness) {
            best_compactness = compactness;
            memcpy(out, centers, center_values * sizeof(float));
        }
    }
    status = best_compactness < DBL_MAX ? CN_OK : CN_KMEANS_NO_CONVERGENCE;
cleanup:
    free(transposed); free(seeds); free(counts); free(labels); free(distances);
    free(temp); free(scratch); free(storage);
    return status;
}
