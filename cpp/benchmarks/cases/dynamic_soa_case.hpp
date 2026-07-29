#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobench.h>

#include "../../include/k_means/dynamic_d/input.hpp"
#include "../../include/io/binary.hpp"

struct dynamic_soa_case {
    static constexpr int nanobench_argc = 7;
    static constexpr int callgrind_argc = 4;

    static std::string nanobench_usage(const char* program) {
        return std::string("Usage: ") + program
            + " <binary_file> <N> <D> <nanobench_json_out>"
              " <bench_epochs> <min_epoch_seconds>";
    }

    static std::string callgrind_usage(const char* program) {
        return std::string("Usage: ") + program
            + " <dataset_bin> <N> <D>";
    }

    static dynamic_soa_case make_for_nanobench(int, char* argv[]) {
        dynamic_soa_case out{
            argv[1],
            static_cast<std::size_t>(std::stoull(argv[2])),
            static_cast<std::size_t>(std::stoull(argv[3]))
        };

        out.nanobench_json_out_ = argv[4];
        out.bench_epochs_ = static_cast<std::size_t>(std::stoull(argv[5]));
        out.min_epoch_seconds_ = std::stod(argv[6]);

        return out;
    }

    static dynamic_soa_case make_for_callgrind(int, char* argv[]) {
        return dynamic_soa_case{
            argv[1],
            static_cast<std::size_t>(std::stoull(argv[2])),
            static_cast<std::size_t>(std::stoull(argv[3]))
        };
    }

    std::string title() const {
        return "EVE K-Means " + std::to_string(D_) + "D (AoS to Native Layout)";
    }

    std::string run_name() const {
        return "aos_to_dynamic_soa";
    }

    const std::string& nanobench_json_out() const { return nanobench_json_out_; }
    std::size_t bench_epochs() const { return bench_epochs_; }
    double min_epoch_seconds() const { return min_epoch_seconds_; }

    void run_once() {
        copy_aos_to_dynamic_samples(raw_aos_data_, N_, D_, samples_);
    }

    void keep_alive() const {
        ankerl::nanobench::doNotOptimizeAway(samples_.data.data());
        ankerl::nanobench::doNotOptimizeAway(samples_.data.size());
    }

    void write_outputs() const {}

private:
    dynamic_soa_case(
        const std::string& dataset_bin,
        std::size_t N,
        std::size_t D
    )
        : N_(N),
          D_(D) {
        if (D_ == 0) {
            throw std::runtime_error(
                "Dynamic SoA dimension count must be positive"
            );
        }
        raw_aos_data_ = read_aos_f32(dataset_bin, N_, D_);
        samples_ = samples_soa_storage(N_, D_);
    }

    std::size_t N_ = 0;
    std::size_t D_ = 0;
    std::vector<float> raw_aos_data_;
    samples_soa_storage samples_;

    std::string nanobench_json_out_;
    std::size_t bench_epochs_ = 0;
    double min_epoch_seconds_ = 0.0;
};
