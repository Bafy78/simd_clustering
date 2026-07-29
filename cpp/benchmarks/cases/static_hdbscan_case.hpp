#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "../../include/hdbscan/static_d/distance.hpp"
#include "../../include/io/binary.hpp"
#include "../../include/layout/static_soa.hpp"
#include "hdbscan_case_common.hpp"

template<std::size_t Dim>
struct static_hdbscan_distance_backend {
    hdbscan_static_samples_soa_vector<Dim> samples;

    static_hdbscan_distance_backend(
        const std::string& stage,
        const std::vector<std::string>& input_bins,
        std::size_t N
    )
        : samples(
            eve::algo::no_init,
            (stage == "distance" || stage == "full") ? N : 0
        ) {
        if (stage == "distance" || stage == "full") {
            const auto raw_aos_data = read_aos_f64(input_bins.at(0), N, Dim);
            copy_aos_to_hdbscan_samples<Dim>(raw_aos_data, N, samples);
        }
    }

    void compute(
        hdbscan_aligned_real_vector& distances,
        hdbscan_aligned_real_vector& core,
        std::size_t min_samples
    ) const {
        squared_euclidean_distance_matrix_and_core_distances<Dim>(
            samples,
            distances,
            core,
            min_samples
        );
    }
};

struct static_hdbscan_case
    : hdbscan_case_common<static_hdbscan_distance_backend<D>> {
    using backend_type = static_hdbscan_distance_backend<D>;
    using base_type = hdbscan_case_common<backend_type>;

    static constexpr int nanobench_argc = 9;
    static constexpr int callgrind_argc = 6;

    static std::string nanobench_usage(const char* program) {
        return std::string("Usage: ") + program
            + " <stage> <input_bin...> <N> <min_samples> <metrics_json_out>"
              " <nanobench_json_out> <bench_epochs> <min_epoch_seconds>";
    }

    static std::string callgrind_usage(const char* program) {
        return std::string("Usage: ") + program
            + " <stage> <input_bin...> <N> <min_samples> <metrics_json_out>";
    }

    static static_hdbscan_case make_for_nanobench(int argc, char* argv[]) {
        constexpr int tail_argc = 6;
        const auto input_bins = hdbscan_input_bins_from_argv(
            argc,
            argv,
            tail_argc,
            "static_hdbscan_case"
        );

        static_hdbscan_case out{
            argv[1],
            input_bins,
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

    static static_hdbscan_case make_for_callgrind(int argc, char* argv[]) {
        constexpr int tail_argc = 3;
        const auto input_bins = hdbscan_input_bins_from_argv(
            argc,
            argv,
            tail_argc,
            "static_hdbscan_case"
        );

        static_hdbscan_case out{
            argv[1],
            input_bins,
            static_cast<std::size_t>(std::stoull(argv[argc - 3])),
            static_cast<std::size_t>(std::stoull(argv[argc - 2]))
        };
        out.set_metrics_output(argv[argc - 1]);
        return out;
    }

private:
    static_hdbscan_case(
        const std::string& stage,
        const std::vector<std::string>& input_bins,
        std::size_t N,
        std::size_t min_samples
    )
        : base_type(
            stage,
            input_bins,
            N,
            D,
            min_samples,
            "static",
            backend_type(stage, input_bins, N)
        ) {}
};
