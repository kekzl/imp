// B-176: input_audio rides with image parts only on a model with both Gemma-4 towers; video never
// mixes. A mixed request's prefix-cache salt covers the pictures and the clips; a clip's pad sits at its
// part under the Jinja template, else ahead of the first user turn.

#include "audio_mix.h"
#include "audio/audio_features.h"
#include "model/image_placeholders.h"
#include "vision_parts.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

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

// Clips sit at their part only where the pictures, if any, take the model's own Jinja template too.
TEST(AudioMixPolicy, InPlaceOnlyUnderTheJinjaTemplate) {
    using imp::server::audio_in_place;
    EXPECT_TRUE(audio_in_place(true, false, false));    // audio alone, Jinja
    EXPECT_TRUE(audio_in_place(true, true, true));      // pictures on the template route
    EXPECT_FALSE(audio_in_place(true, true, false));    // pictures on the mmproj render
    EXPECT_FALSE(audio_in_place(false, false, false));  // hard-coded --chat-template
    EXPECT_FALSE(audio_in_place(false, true, true));
}

TEST(AudioMixPolicy, PadsGoToTheirPartOrAheadOfTheFirstUserTurn) {
    using imp::server::kAudioPartMark;
    using imp::server::kVisionPartMark;
    using imp::server::place_audio_pads;
    const std::string a(kAudioPartMark), v(kVisionPartMark);
    const std::vector<imp::ChatMessage> marked = {{"system", "sys"},
                                                  {"user", "hi"},
                                                  {"assistant", "ok"},
                                                  {"user", "Listen: " + a + " now " + v + a + "\n"}};

    // In place: whitespace beside each clip trimmed (the template trims every text part); pictures keep
    // their marks for route_vision_prompt.
    auto in_place = marked;
    EXPECT_EQ(place_audio_pads(in_place, "<A>", 2, true), "");
    EXPECT_EQ(in_place[1].content, "hi");
    EXPECT_EQ(in_place[3].content, "Listen:<A>now " + v + "<A>");

    // mmproj render / hard-coded template: marks gone, the pads ahead of the first user turn's text.
    auto ahead = marked;
    EXPECT_EQ(place_audio_pads(ahead, "<A>", 2, false), "");
    EXPECT_EQ(ahead[1].content, "<A><A>hi");
    EXPECT_EQ(ahead[3].content, "Listen:  now " + v + "\n");

    // A clip count that does not pair with the marks: 400, nothing placed.
    auto short_by_one = marked;
    EXPECT_NE(place_audio_pads(short_by_one, "<A>", 1, true), "");
    EXPECT_EQ(short_by_one[3].content, marked[3].content);
}
