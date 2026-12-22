#include "model/image_placeholders.h"

#include <algorithm>
#include <cstdio>

namespace imp {

std::expected<void, std::string> expand_image_placeholders(std::vector<int32_t>& tokens, int32_t pad_id,
                                                           const std::vector<int>& counts) {
    size_t found = 0;
    for (int32_t t : tokens)
        if (t == pad_id)
            ++found;
    if (found != counts.size())
        return std::unexpected("prompt holds " + std::to_string(found) + " image placeholder(s) but " +
                               std::to_string(counts.size()) + " image(s) were encoded");
    for (size_t k = 0; k < counts.size(); ++k)
        if (counts[k] <= 0)
            return std::unexpected("image " + std::to_string(k) + " produced no tokens");
    if (found == 0)
        return {};

    size_t total = tokens.size();
    for (int c : counts)
        total += static_cast<size_t>(c) - 1;

    std::vector<int32_t> out;
    out.reserve(total);
    size_t k = 0;
    for (int32_t t : tokens) {
        if (t != pad_id) {
            out.push_back(t);
            continue;
        }
        out.insert(out.end(), static_cast<size_t>(counts[k]), pad_id);
        ++k;
    }
    tokens = std::move(out);
    return {};
}

std::expected<void, std::string> expand_video_placeholders(
    std::vector<int32_t>& tokens, int32_t video_pad_id, int32_t vision_start_id, int32_t vision_end_id,
    const std::vector<VideoPlaceholderLayout>& videos) {
    const size_t found = static_cast<size_t>(std::count(tokens.begin(), tokens.end(), video_pad_id));
    if (found != videos.size())
        return std::unexpected("prompt holds " + std::to_string(found) + " video placeholder(s) but " +
                               std::to_string(videos.size()) + " video(s) were encoded");
    for (size_t k = 0; k < videos.size(); ++k) {
        const VideoPlaceholderLayout& v = videos[k];
        if (v.tokens_per_group <= 0 || v.stamp_ids.empty())
            return std::unexpected("video " + std::to_string(k) + " produced no tokens");
        if (!v.group_tokens.empty() &&
            (v.group_tokens.size() != v.stamp_ids.size() || v.group_tokens[0] <= 0 ||
             std::any_of(v.group_tokens.begin(), v.group_tokens.end(), [](int c) { return c < 0; })))
            return std::unexpected("video " + std::to_string(k) + " has an invalid per-pair token count");
    }
    if (found == 0)
        return {};

    std::vector<int32_t> out;
    out.reserve(tokens.size());
    size_t k = 0;
    for (int32_t t : tokens) {
        if (t != video_pad_id) {
            out.push_back(t);
            continue;
        }
        const VideoPlaceholderLayout& v = videos[k++];
        for (size_t g = 0; g < v.stamp_ids.size(); ++g) {
            const auto& stamp = v.stamp_ids[g];
            const int pads = v.group_tokens.empty() ? v.tokens_per_group : v.group_tokens[g];
            out.insert(out.end(), stamp.begin(), stamp.end());
            out.push_back(vision_start_id);
            out.insert(out.end(), static_cast<size_t>(pads), video_pad_id);
            out.push_back(vision_end_id);
        }
    }
    tokens = std::move(out);
    return {};
}

std::vector<double> qwen_video_group_seconds(std::span<const double> frame_seconds, int temporal_patch_size) {
    std::vector<double> out;
    if (frame_seconds.empty() || temporal_patch_size <= 0)
        return out;
    const size_t T = static_cast<size_t>(temporal_patch_size);
    const size_t n = frame_seconds.size();
    for (size_t i = 0; i < n; i += T)
        out.push_back((frame_seconds[i] + frame_seconds[std::min(i + T - 1, n - 1)]) / 2);
    return out;
}

std::string qwen_video_timestamp_text(double seconds) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "<%.1f seconds>", seconds);
    return buf;
}

std::vector<uint8_t> fold_video_pads(std::vector<int32_t>& tokens, int32_t image_pad_id,
                                     int32_t video_pad_id) {
    if (video_pad_id < 0 || image_pad_id < 0 ||
        std::find(tokens.begin(), tokens.end(), video_pad_id) == tokens.end())
        return {};
    std::vector<uint8_t> types(tokens.size(), 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == image_pad_id) {
            types[i] = 1;
        } else if (tokens[i] == video_pad_id) {
            types[i] = 2;
            tokens[i] = image_pad_id;
        }
    }
    return types;
}

std::expected<void, std::string> expand_internvl_image_placeholders(std::vector<int32_t>& tokens,
                                                                    int32_t context_id, int32_t start_id,
                                                                    int32_t end_id, int n_images,
                                                                    int tokens_per_image) {
    const auto found = std::count(tokens.begin(), tokens.end(), context_id);
    if (found != n_images)
        return std::unexpected("prompt holds " + std::to_string(found) + " image placeholder(s) but " +
                               std::to_string(n_images) + " image(s) were encoded");
    if (tokens_per_image <= 0 || start_id < 0 || end_id < 0)
        return std::unexpected("InternVL image tokens are not configured");
    std::vector<int32_t> out;
    out.reserve(tokens.size() + (static_cast<size_t>(n_images) * (tokens_per_image + 1)));
    for (int32_t t : tokens) {
        if (t != context_id) {
            out.push_back(t);
            continue;
        }
        out.push_back(start_id);
        out.insert(out.end(), static_cast<size_t>(tokens_per_image), context_id);
        out.push_back(end_id);
    }
    tokens = std::move(out);
    return {};
}

namespace {

// pad -> start + counts[k] x pad + end; `kind` / `parts` name the medium in a refusal.
std::expected<void, std::string> expand_wrapped(std::vector<int32_t>& tokens, int32_t pad_id,
                                                int32_t start_id, int32_t end_id,
                                                const std::vector<int>& counts, const std::string& kind,
                                                const char* parts) {
    const auto found = std::count(tokens.begin(), tokens.end(), pad_id);
    if (static_cast<size_t>(found) != counts.size())
        return std::unexpected("prompt holds " + std::to_string(found) + " " + kind + " placeholder(s) but " +
                               std::to_string(counts.size()) + " " + parts);
    if (pad_id < 0 || start_id < 0 || end_id < 0)
        return std::unexpected(kind + " tokens are not configured");
    size_t extra = 0;
    for (int c : counts) {
        if (c <= 0)
            return std::unexpected("one " + kind + " part encodes to no token");
        extra += static_cast<size_t>(c) + 1;
    }
    std::vector<int32_t> out;
    out.reserve(tokens.size() + extra);
    size_t k = 0;
    for (int32_t t : tokens) {
        if (t != pad_id) {
            out.push_back(t);
            continue;
        }
        out.push_back(start_id);
        out.insert(out.end(), static_cast<size_t>(counts[k++]), pad_id);
        out.push_back(end_id);
    }
    tokens = std::move(out);
    return {};
}

}  // namespace

std::expected<void, std::string> expand_wrapped_image_placeholders(std::vector<int32_t>& tokens,
                                                                   int32_t pad_id, int32_t start_id,
                                                                   int32_t end_id,
                                                                   const std::vector<int>& counts) {
    return expand_wrapped(tokens, pad_id, start_id, end_id, counts, "image", "image(s) were encoded");
}

std::expected<void, std::string> expand_audio_placeholders(std::vector<int32_t>& tokens, int32_t audio_id,
                                                           int32_t boa_id, int32_t eoa_id,
                                                           const std::vector<int>& counts) {
    return expand_wrapped(tokens, audio_id, boa_id, eoa_id, counts, "audio", "input_audio part(s) were sent");
}

size_t image_content_hash(std::span<const uint8_t> data) {
    size_t h = 0xcbf29ce484222325ULL;
    for (const uint8_t b : data) {
        h ^= b;
        h *= 0x100000001b3ULL;
    }
    return h ? h : 1;  // 0 is the cache's "no image" sentinel
}

size_t combine_image_hash(size_t running, size_t next) {
    if (running == 0)
        return next;
    // FNV-style mix, so swapping two images changes the result. Never returns
    // 0: that value means "no image" to the prefix cache.
    const size_t h = (running * 0x100000001b3ULL) ^ next;
    return h ? h : 1;
}

int image_tokens_before(const std::vector<int32_t>& tokens, int32_t pad_id, int upto, int32_t pad_id2) {
    if (upto <= 0)
        return 0;
    const size_t end = std::min(static_cast<size_t>(upto), tokens.size());
    int n = 0;
    for (size_t i = 0; i < end; ++i)
        n += (tokens[i] == pad_id || (pad_id2 >= 0 && tokens[i] == pad_id2));
    return n;
}

std::expected<std::vector<int>, std::string> image_pad_positions(const std::vector<int32_t>& tokens,
                                                                 int32_t pad_id,
                                                                 const std::vector<int>& counts) {
    std::vector<int> at;
    for (size_t i = 0; i < tokens.size(); ++i)
        if (tokens[i] == pad_id)
            at.push_back(static_cast<int>(i));
    if (counts.empty())
        return std::unexpected(std::string("no picture to place"));
    size_t total = 0;
    for (size_t k = 0; k < counts.size(); ++k) {
        if (counts[k] <= 0)
            return std::unexpected("picture " + std::to_string(k) + " has no tokens");
        total += static_cast<size_t>(counts[k]);
    }
    if (total != at.size())
        return std::unexpected("prompt reserves " + std::to_string(at.size()) + " image tokens, its " +
                               std::to_string(counts.size()) + " picture(s) need " + std::to_string(total));
    return at;
}

}  // namespace imp
