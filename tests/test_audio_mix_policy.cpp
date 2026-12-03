// B-176: input_audio rides with image parts only on a model with both Gemma-4 towers; video never
// mixes. A mixed request's prefix-cache salt covers the pictures and the clips.

#include "audio_mix.h"
#include "audio/audio_features.h"
#include "model/image_placeholders.h"
#include "vision_parts.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>

using imp::server::audio_mix_error;
using imp::server::kAudioMixRefusal;

TEST(AudioMixPolicy, RefusalMatrix) {
    struct Row {
        bool images, videos, model_mixes, ok;
    };
    // Every combination; only "pictures on a model with both towers" and "audio alone" run.
    const Row rows[] = {
        {false, false, false, true}, {false, false, true, true},  {true, false, true, true},
        {true, false, false, false}, {false, true, false, false}, {false, true, true, false},
        {true, true, true, false},   {true, true, false, false},
    };
    for (const Row& r : rows) {
        const std::string err = audio_mix_error(r.images, r.videos, r.model_mixes);
        EXPECT_EQ(err.empty(), r.ok) << "images " << r.images << " videos " << r.videos << " mixes "
                                     << r.model_mixes;
        if (!r.ok) {
            EXPECT_EQ(err, kAudioMixRefusal) << "the refusal keeps its message";
        }
    }
}

// The clip hashes join after the pictures: the same pictures with another clip must salt differently.
TEST(AudioMixPolicy, ClipHashesFoldIntoThePictureSalt) {
    auto clip = [](size_t h) {
        auto a = std::make_shared<imp::AudioFeatures>();
        a->content_hash = h;
        return a;
    };
    ChatStateSnapshot a;
    a.vision_content_hash = 0x1111;  // what vision_parts_hash wrote for one picture
    a.vision_part_hashes = {0x1111};
    a.audio_inputs = {clip(0x2222)};
    fold_audio_hashes(a);
    EXPECT_EQ(a.vision_content_hash, imp::combine_image_hash(0x1111, 0x2222));
    ASSERT_EQ(a.vision_part_hashes.size(), 2u);
    EXPECT_EQ(a.vision_part_hashes[1], 0x2222u);

    ChatStateSnapshot b;
    b.vision_content_hash = 0x1111;
    b.vision_part_hashes = {0x1111};
    b.audio_inputs = {clip(0x3333)};
    fold_audio_hashes(b);
    EXPECT_NE(a.vision_content_hash, b.vision_content_hash);

    ChatStateSnapshot none;  // no clips: the picture salt stays as written
    none.vision_content_hash = 0x1111;
    fold_audio_hashes(none);
    EXPECT_EQ(none.vision_content_hash, 0x1111u);
}
