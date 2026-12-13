#pragma once

/// Benchmark case of a runtime-D greedy K-Means++ seeding, generic over the version that runs
/// it, on the layout of the EVE dynamic-D case.

#include <cstddef>
#include <stdexcept>
#include <string>

#include <nanobench.h>

#include "../../include/io/binary.hpp"
#include "../../include/k_means/dynamic_d/input.hpp"

template<class Version>
struct runtime_pp_case {
    static constexpr int nanobench_argc = 8;
    static constexpr int callgrind_argc = 5;

    static std::string nanobench_usage(const char* program) {
        return std::string("Usage: ") + program
            + " <binary_file> <N> <D> <K> <nanobench_json_out>"
              " <bench_epochs> <min_epoch_seconds>";
    }

    static std::string callgrind_usage(const char* program) {
        return std::string("Usage: ") + program + " <dataset_bin> <N> <D> <K>";
    }

    static runtime_pp_case make_for_nanobench(int, char* argv[]) {
        runtime_pp_case out = make_for_callgrind(0, argv);

        out.nanobench_json_out_ = argv[5];
        out.bench_epochs_ = static_cast<std::size_t>(std::stoull(argv[6]));
        out.min_epoch_seconds_ = std::stod(argv[7]);

        return out;
    }

    static runtime_pp_case make_for_callgrind(int, char* argv[]) {
        return runtime_pp_case{
            argv[1],
            static_cast<std::size_t>(std::stoull(argv[2])),
            static_cast<std::size_t>(std::stoull(argv[3])),
            std::stoi(argv[4])
        };
    }

    std::string title() const {
        return Version::title(D_);
    }

    std::string run_name() const {
        return "kmeans_pp";
    }

    const std::string& nanobench_json_out() const { return nanobench_json_out_; }
    std::size_t bench_epochs() const { return bench_epochs_; }
    double min_epoch_seconds() const { return min_epoch_seconds_; }

    void run_once() {
        final_centroids_ = Version::seed(samples_storage_.view(), K_);
    }

    void keep_alive() const {
        ankerl::nanobench::doNotOptimizeAway(final_centroids_.row_major.data());
        ankerl::nanobench::doNotOptimizeAway(final_centroids_.row_major.size());
    }

    void write_outputs() const {}

private:
    runtime_pp_case(const std::string& dataset_bin, std::size_t N, std::size_t D, int K)
        : N_(N),
          D_(D),
          K_(K) {
        if (D_ == 0) {
            throw std::runtime_error("K-Means++ dimension count must be positive");
        }
        if (K_ <= 0) {
            throw std::runtime_error("K-Means++ cluster count must be positive");
        }

        auto raw_samples = read_aos_f32(dataset_bin, N_, D_);
        samples_storage_ = make_dynamic_samples_from_aos(raw_samples, N_, D_);
    }

    std::size_t N_ = 0;
    std::size_t D_ = 0;
    int K_ = 0;
    std::string nanobench_json_out_;
    std::size_t bench_epochs_ = 0;
    double min_epoch_seconds_ = 0.0;

    samples_soa_storage samples_storage_;
    centroids_storage final_centroids_;
};
