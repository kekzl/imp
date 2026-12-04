// DoLa candidate layers (core/dola.h) against HF transformers' rule (generation/utils.py v4.49
// _dola_decoding).

#include <gtest/gtest.h>
#include "core/dola.h"

#include <string>
#include <vector>

namespace imp {
namespace {

DolaSpec mode(DolaSpec::Mode m) {
    DolaSpec d;
    d.mode = m;
    return d;
}

TEST(DolaLayers, LowAndHighUpTo40Layers) {
    // Untied 32 layers: low = range(0, 16, 2), high = range(16, 32, 2).
    EXPECT_EQ(dola_resolve_layers(mode(DolaSpec::Mode::Low), 32, false),
              (std::vector<int>{0, 2, 4, 6, 8, 10, 12, 14}));
    EXPECT_EQ(dola_resolve_layers(mode(DolaSpec::Mode::High), 32, false),
              (std::vector<int>{16, 18, 20, 22, 24, 26, 28, 30}));
    // Tied: low starts at 2 (the embedding row is the identity of the head).
    EXPECT_EQ(dola_resolve_layers(mode(DolaSpec::Mode::Low), 28, true),
              (std::vector<int>{2, 4, 6, 8, 10, 12}));
}

TEST(DolaLayers, Over40LayersUseTwentyEitherEnd) {
    EXPECT_EQ(dola_resolve_layers(mode(DolaSpec::Mode::Low), 64, false),
              (std::vector<int>{0, 2, 4, 6, 8, 10, 12, 14, 16, 18}));
    EXPECT_EQ(dola_resolve_layers(mode(DolaSpec::Mode::High), 64, true),
              (std::vector<int>{44, 46, 48, 50, 52, 54, 56, 58, 60, 62}));
}

TEST(DolaLayers, ShallowTiedModels) {
    EXPECT_EQ(dola_resolve_layers(mode(DolaSpec::Mode::Low), 2, true), (std::vector<int>{1}));
    EXPECT_EQ(dola_resolve_layers(mode(DolaSpec::Mode::Low), 4, true), (std::vector<int>{2}));
    EXPECT_TRUE(dola_resolve_layers(mode(DolaSpec::Mode::Low), 0, false).empty());
}

TEST(DolaLayers, ListKeepsValidIndicesOnce) {
    DolaSpec d = mode(DolaSpec::Mode::List);
    d.list = {4, 0, 4, 32, 31, 99};
    EXPECT_EQ(dola_resolve_layers(d, 32, false), (std::vector<int>{4, 0, 31}));
    EXPECT_TRUE(dola_resolve_layers(mode(DolaSpec::Mode::Off), 32, false).empty());
}

TEST(DolaLayers, ParseMode) {
    std::string why;
    EXPECT_EQ(dola_parse_mode("low", why)->mode, DolaSpec::Mode::Low);
    EXPECT_EQ(dola_parse_mode("high", why)->mode, DolaSpec::Mode::High);
    EXPECT_FALSE(dola_parse_mode("mid", why).has_value());
    EXPECT_FALSE(why.empty());
}

}  // namespace
}  // namespace imp
