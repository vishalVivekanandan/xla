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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <complex>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/array3d.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/types.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::SizeIs;

MATCHER_P(NearOrEqualTo, expected, "") {
  const ::testing::AssertionResult result =
      LiteralTestUtil::NearOrEqual(*expected, arg, ErrorSpec{1e-4, 1e-4});
  if (!result) {
    *result_listener << result.message();
    return false;
  }
  return true;
}

constexpr int64_t kFftLength = 16;

class FftSpmdTest : public HloTestBase {
 protected:
  // Runs an FFT whose transformed dimension is sharded across 4 partitions
  // with the given device order, and returns each partition's result.
  absl::StatusOr<std::vector<Literal>> RunShardedFft(absl::string_view devices,
                                                     const Literal& input) {
    const std::string hlo_string = absl::StrReplaceAll(
        R"(
HloModule test

ENTRY main {
  p0 = c64[1,1,16] parameter(0), sharding={replicated}
  x = c64[1,1,16] custom-call(p0), custom_call_target="Sharding",
      sharding={devices=[1,1,4]$DEVICES}
  fft = c64[1,1,16] fft(x), fft_type=FFT, fft_length={16},
      sharding={devices=[1,1,4]$DEVICES}
  ROOT result = c64[1,1,16] copy(fft), sharding={replicated}
}
)",
        {{"$DEVICES", devices}});
    DeviceAssignment device_assignment(/*replica_count=*/1,
                                       /*computation_count=*/4);
    for (int64_t p = 0; p < 4; ++p) {
      device_assignment(0, p) = p;
    }
    HloModuleConfig config = GetModuleConfigForTest(
        /*replica_count=*/1, /*num_partitions=*/4, device_assignment);
    config.set_use_spmd_partitioning(true);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
    return ExecuteReplicated(std::move(module), {&input}, /*num_devices=*/4,
                             &device_assignment, /*run_hlo_passes=*/true,
                             /*use_threads=*/true);
  }

  static Literal Input() {
    Array3D<complex64> input(1, 1, kFftLength);
    for (int64_t k = 0; k < kFftLength; ++k) {
      input(0, 0, k) = complex64(k / 16.0f, (k % 3) / 4.0f);
    }
    return LiteralUtil::CreateR3FromArray3D(input);
  }

  // Direct evaluation of the discrete Fourier transform.
  static Literal ReferenceFft(const Literal& input) {
    Array3D<complex64> output(1, 1, kFftLength);
    for (int64_t j = 0; j < kFftLength; ++j) {
      std::complex<double> sum = 0;
      for (int64_t k = 0; k < kFftLength; ++k) {
        sum += std::complex<double>(input.Get<complex64>({0, 0, k})) *
               std::polar(1.0, -2.0 * std::numbers::pi * j * k / kFftLength);
      }
      output(0, 0, j) = complex64(sum);
    }
    return LiteralUtil::CreateR3FromArray3D(output);
  }
};

TEST_F(FftSpmdTest, ShardedFftDimension) {
  const Literal input = Input();
  const Literal expected = ReferenceFft(input);
  EXPECT_THAT(RunShardedFft("0,1,2,3", input),
              IsOkAndHolds(AllOf(SizeIs(4), Each(NearOrEqualTo(&expected)))));
}

// The partition IDs along the transformed dimension are not in order, as for
// a mesh axis pair given in reverse order.
TEST_F(FftSpmdTest, ShardedFftDimensionWithPermutedDevices) {
  const Literal input = Input();
  const Literal expected = ReferenceFft(input);
  EXPECT_THAT(RunShardedFft("0,2,1,3", input),
              IsOkAndHolds(AllOf(SizeIs(4), Each(NearOrEqualTo(&expected)))));
}

}  // namespace
}  // namespace xla
