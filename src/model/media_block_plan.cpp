#include "model/media_block_plan.h"

#include <algorithm>
#include <cstddef>

namespace imp {

namespace {

std::string count_error(const char* what, int64_t found, int64_t need, size_t parts) {
    return "prompt holds " + std::to_string(found) + " " + what + " placeholder(s) but its " +
           std::to_string(parts) + " " + what + " part(s) fill " + std::to_string(need) + " rows";
}

// Walk state of one kind: blocks still to open and rows left in the open one.
struct Cursor {
    int next = 0;
    int left = 0;
};

}  // namespace

std::expected<std::vector<MediaBlock>, std::string> plan_media_blocks(std::span<const int32_t> tokens,
                                                                      int32_t image_id, int n_images,
                                                                      int image_rows, int32_t audio_id,
                                                                      std::span<const int> audio_rows) {
    if (image_id < 0 || audio_id < 0)
        return std::unexpected(std::string("the image or audio placeholder id is not configured"));
    if (image_id == audio_id)
        return std::unexpected(std::string("image and audio share one placeholder id"));
    if (n_images < 0 || (n_images > 0 && image_rows <= 0))
        return std::unexpected(std::string("a picture encodes to no row"));
    int64_t audio_need = 0;
    for (const int r : audio_rows) {
        if (r <= 0)
            return std::unexpected(std::string("an audio clip encodes to no row"));
        audio_need += r;
    }
    const auto image_found = static_cast<int64_t>(std::count(tokens.begin(), tokens.end(), image_id));
    const auto audio_found = static_cast<int64_t>(std::count(tokens.begin(), tokens.end(), audio_id));
    const int64_t image_need = static_cast<int64_t>(n_images) * image_rows;
    if (image_found != image_need)
        return std::unexpected(count_error("image", image_found, image_need, static_cast<size_t>(n_images)));
    if (audio_found != audio_need)
        return std::unexpected(count_error("audio", audio_found, audio_need, audio_rows.size()));

    std::vector<MediaBlock> blocks;
    blocks.reserve(static_cast<size_t>(n_images) + audio_rows.size());
    Cursor img, aud;
    int row = 0;
    for (const int32_t t : tokens) {
        const bool is_image = t == image_id;
        if (!is_image && t != audio_id)
            continue;
        Cursor& own = is_image ? img : aud;
        const Cursor& other = is_image ? aud : img;
        if (other.left > 0)
            return std::unexpected(std::string(is_image ? "audio clip " : "picture ") +
                                   std::to_string(other.next - 1) + " is cut by " +
                                   (is_image ? "an image" : "an audio") + " placeholder");
        if (own.left == 0) {
            const int rows = is_image ? image_rows : audio_rows[static_cast<size_t>(own.next)];
            blocks.push_back(
                {is_image ? MediaBlock::Kind::Image : MediaBlock::Kind::Audio, own.next, row, rows});
            ++own.next;
            own.left = rows;
        }
        --own.left;
        ++row;
    }
    return blocks;
}

}  // namespace imp
