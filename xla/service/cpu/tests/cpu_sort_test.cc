/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace cpu {
namespace {

class CpuSortTest : public HloTestBase {};

// Regression test for https://github.com/openxla/xla/issues/47366: a sort
// comparator containing computation-calling ops (map, reduce) crashed the
// thunk emitter because the called computations were never emitted.
TEST_F(CpuSortTest, ComparatorCallingNestedComputations) {
  const std::string hlo_text = R"(
HloModule sort_comparator_with_nested_computations

add_f32 {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add = f32[] add(a, b)
}

double_f32 {
  x = f32[] parameter(0)
  two = f32[] constant(2)
  ROOT mul = f32[] multiply(x, two)
}

compare {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  bcast0 = f32[2] broadcast(p0), dimensions={}
  bcast1 = f32[2] broadcast(p1), dimensions={}
  iota = f32[2] iota(), iota_dimension=0
  sum0 = f32[2] add(bcast0, iota)
  sum1 = f32[2] add(bcast1, iota)
  m0 = f32[2] map(sum0), to_apply=double_f32
  m1 = f32[2] map(sum1), to_apply=double_f32
  zero = f32[] constant(0)
  r0 = f32[] reduce(m0, zero), dimensions={0}, to_apply=add_f32
  r1 = f32[] reduce(m1, zero), dimensions={0}, to_apply=add_f32
  ROOT lt = pred[] compare(r0, r1), direction=LT
}

ENTRY entry {
  p = f32[8] parameter(0)
  ROOT sort = f32[8] sort(p), dimensions={0}, is_stable=true, to_apply=compare
}
)";

  // The comparator orders by 4*p+2, which is equivalent to p0 < p1.
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  Literal input = LiteralUtil::CreateR1<float>({3, -1, 7, 0, -5, 2, 8, 1});
  TF_ASSERT_OK_AND_ASSIGN(const Literal result,
                          Execute(std::move(module), {&input}));
  LiteralTestUtil::ExpectR1Equal<float>({-5, -1, 0, 1, 2, 3, 7, 8}, result);
}

struct SubByteTestCase {
  std::string type;
  std::vector<int32_t> input;
  std::vector<int32_t> sorted;
  int32_t argmax;
  // kConvertInput wrapped to the type's range.
  std::vector<int32_t> wrapped;
};

constexpr int32_t kConvertInput[] = {-3, -2, -1, 0, 1, 2, 3, 4};

class CpuSubByteIntTest
    : public HloTestBase,
      public ::testing::WithParamInterface<SubByteTestCase> {};

TEST_P(CpuSubByteIntTest, Sort) {
  const std::string hlo_text = absl::Substitute(R"hlo(
HloModule sort

compare {
  p0 = $0[] parameter(0)
  p1 = $0[] parameter(1)
  ROOT lt = pred[] compare(p0, p1), direction=LT
}

ENTRY entry {
  p = s32[8] parameter(0)
  narrow = $0[8] convert(p)
  sort = $0[8] sort(narrow), dimensions={0}, to_apply=compare
  ROOT wide = s32[8] convert(sort)
}
)hlo",
                                                GetParam().type);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  Literal input = LiteralUtil::CreateR1<int32_t>(GetParam().input);
  ASSERT_OK_AND_ASSIGN(const Literal result,
                       Execute(std::move(module), {&input}));
  LiteralTestUtil::ExpectR1Equal<int32_t>(GetParam().sorted, result);
}

TEST_P(CpuSubByteIntTest, ArgMax) {
  const std::string hlo_text =
      absl::Substitute(R"hlo(
HloModule argmax

argmax {
  max = $0[] parameter(0)
  max_index = s32[] parameter(1)
  value = $0[] parameter(2)
  index = s32[] parameter(3)
  gt = pred[] compare(value, max), direction=GT
  new_max = $0[] select(gt, value, max)
  new_index = s32[] select(gt, index, max_index)
  ROOT tuple = ($0[], s32[]) tuple(new_max, new_index)
}

ENTRY entry {
  p = s32[8] parameter(0)
  narrow = $0[8] convert(p)
  iota = s32[8] iota(), iota_dimension=0
  min = $0[] constant($1)
  zero = s32[] constant(0)
  reduce = ($0[], s32[]) reduce(narrow, iota, min, zero), dimensions={0}, to_apply=argmax
  ROOT index = s32[] get-tuple-element(reduce), index=1
}
)hlo",
                       GetParam().type, GetParam().sorted.front());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  Literal input = LiteralUtil::CreateR1<int32_t>(GetParam().input);
  ASSERT_OK_AND_ASSIGN(const Literal result,
                       Execute(std::move(module), {&input}));
  LiteralTestUtil::ExpectR0Equal<int32_t>(GetParam().argmax, result);
}

TEST_P(CpuSubByteIntTest, Convert) {
  const std::string hlo_text = absl::Substitute(R"hlo(
HloModule convert

ENTRY entry {
  p = s32[8] parameter(0)
  narrow = $0[8] convert(p)
  ROOT wide = f32[8] convert(narrow)
}
)hlo",
                                                GetParam().type);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  Literal input = LiteralUtil::CreateR1<int32_t>(kConvertInput);
  ASSERT_OK_AND_ASSIGN(const Literal result,
                       Execute(std::move(module), {&input}));
  std::vector<float> expected(GetParam().wrapped.begin(),
                              GetParam().wrapped.end());
  LiteralTestUtil::ExpectR1Equal<float>(expected, result);
}

INSTANTIATE_TEST_SUITE_P(
    AllTypes, CpuSubByteIntTest,
    ::testing::ValuesIn<SubByteTestCase>({
        {"s1",
         {-1, 0, 0, -1, -1, 0, -1, -1},
         {-1, -1, -1, -1, -1, 0, 0, 0},
         1,
         {-1, 0, -1, 0, -1, 0, -1, 0}},
        {"u1",
         {0, 0, 1, 0, 1, 1, 0, 0},
         {0, 0, 0, 0, 0, 1, 1, 1},
         2,
         {1, 0, 1, 0, 1, 0, 1, 0}},
        {"s2",
         {-2, 0, -1, 1, 0, -2, 1, -1},
         {-2, -2, -1, -1, 0, 0, 1, 1},
         3,
         {1, -2, -1, 0, 1, -2, -1, 0}},
        {"u2",
         {0, 2, 1, 0, 3, 1, 2, 3},
         {0, 0, 1, 1, 2, 2, 3, 3},
         4,
         {1, 2, 3, 0, 1, 2, 3, 0}},
        {"s4",
         {-8, 3, 0, -1, 2, 7, -5, 4},
         {-8, -5, -1, 0, 2, 3, 4, 7},
         5,
         {-3, -2, -1, 0, 1, 2, 3, 4}},
        {"u4",
         {0, 9, 3, 14, 7, 1, 15, 8},
         {0, 1, 3, 7, 8, 9, 14, 15},
         6,
         {13, 14, 15, 0, 1, 2, 3, 4}},
    }),
    [](const ::testing::TestParamInfo<SubByteTestCase>& info) {
      return info.param.type;
    });

}  // namespace
}  // namespace cpu
}  // namespace xla
