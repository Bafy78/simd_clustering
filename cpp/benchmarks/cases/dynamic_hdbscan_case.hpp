#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "../../include/hdbscan/dynamic_d/distance.hpp"
#include "../../include/hdbscan/dynamic_d/input.hpp"
#include "../../include/io/binary.hpp"
#include "hdbscan_case_common.hpp"

struct dynamic_hdbscan_distance_backend {
    hdbscan_dynamic_samples_storage samples;

    dynamic_hdbscan_distance_backend(
        const std::string& stage,
        const std::vector<std::string>& input_bins,
        std::size_t N,
        std::size_t D
    ) {
        if (D == 0) {
            throw std::invalid_argument("Dynamic HDBSCAN dimension count must be positive");
        }
        if (stage == "distance" || stage == "full") {
            const auto raw_aos_data = read_aos_f64(input_bins.at(0), N, D);
            samples = make_dynamic_hdbscan_samples_from_aos(raw_aos_data, N, D);
        }
    }

    void compute(
        hdbscan_aligned_real_vector& distances,
        hdbscan_aligned_real_vector& core,
        std::size_t min_samples
    ) const {
        squared_euclidean_distance_matrix_and_core_distances(
            samples.view(),
            distances,
            core,
            min_samples
        );
    }
};

struct dynamic_hdbscan_case
    : hdbscan_case_common<dynamic_hdbscan_distance_backend> {
    using backend_type = dynamic_hdbscan_distance_backend;
    using base_type = hdbscan_case_common<backend_type>;

    static constexpr int nanobench_argc = 10;
    static constexpr int callgrind_argc = 7;

    static std::string nanobench_usage(const char* program) {
        return std::string("Usage: ") + program
            + " <stage> <input_bin...> <N> <D> <min_samples> <metrics_json_out>"
              " <nanobench_json_out> <bench_epochs> <min_epoch_seconds>";
    }

    static std::string callgrind_usage(const char* program) {
        return std::string("Usage: ") + program
            + " <stage> <input_bin...> <N> <D> <min_samples> <metrics_json_out>";
    }

    static dynamic_hdbscan_case make_for_nanobench(int argc, char* argv[]) {
        constexpr int tail_argc = 7;
        const auto input_bins = hdbscan_input_bins_from_argv(
            argc,
            argv,
            tail_argc,
            "dynamic_hdbscan_case"
        );

        dynamic_hdbscan_case out{
            argv[1],
            input_bins,
            static_cast<std::size_t>(std::stoull(argv[argc - 7])),
            static_cast<std::size_t>(std::stoull(argv[argc - 6])),
            static_cast<std::size_t>(std::stoull(argv[argc - 5]))
        };
        out.set_nanobench_outputs(
            argv[argc - 4],
            argv[argc - 3],
            static_cast<std::size_t>(std::stoull(argv[argc - 2])),
            std::stod(argv[argc - 1])
        );
        return out;
    }

    static dynamic_hdbscan_case make_for_callgrind(int argc, char* argv[]) {
        constexpr int tail_argc = 4;
        const auto input_bins = hdbscan_input_bins_from_argv(
            argc,
            argv,
            tail_argc,
            "dynamic_hdbscan_case"
        );

        dynamic_hdbscan_case out{
            argv[1],
            input_bins,
            static_cast<std::size_t>(std::stoull(argv[argc - 4])),
            static_cast<std::size_t>(std::stoull(argv[argc - 3])),
            static_cast<std::size_t>(std::stoull(argv[argc - 2]))
        };
        out.set_metrics_output(argv[argc - 1]);
        return out;
    }

private:
    dynamic_hdbscan_case(
        const std::string& stage,
        const std::vector<std::string>& input_bins,
        std::size_t N,
        std::size_t D,
        std::size_t min_samples
    )
        : base_type(
            stage,
            input_bins,
            N,
            D,
            min_samples,
            "dynamic",
            backend_type(stage, input_bins, N, D)
        ) {}
};
