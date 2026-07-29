#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nanobench.h>

#include "../../include/hdbscan/mst.hpp"
#include "../../include/hdbscan/linkage.hpp"
#include "../../include/hdbscan/select.hpp"
#include "../../include/hdbscan/metrics.hpp"
#include "../../include/io/binary.hpp"

inline std::vector<std::string> hdbscan_input_bins_from_argv(
    int argc,
    char* argv[],
    int tail_argc,
    const char* case_name
) {
    if (argc < 2 + 1 + tail_argc) {
        throw std::invalid_argument(
            std::string(case_name) + " invocation is missing input artifacts"
        );
    }

    std::vector<std::string> input_bins;
    input_bins.reserve(static_cast<std::size_t>(argc - 2 - tail_argc));
    for (int i = 2; i < argc - tail_argc; ++i) {
        input_bins.emplace_back(argv[i]);
    }
    return input_bins;
}

template<class DistanceBackend>
struct hdbscan_case_common {
    std::string title() const {
        return "EVE HDBSCAN " + std::to_string(D_) + "D [" + stage_ + "] " + variant_;
    }

    std::string run_name() const {
        return "hdbscan_" + stage_ + "_" + variant_;
    }

    const std::string& nanobench_json_out() const { return nanobench_json_out_; }
    std::size_t bench_epochs() const { return bench_epochs_; }
    double min_epoch_seconds() const { return min_epoch_seconds_; }

    void set_nanobench_outputs(
        std::string metrics_json_out,
        std::string nanobench_json_out,
        std::size_t bench_epochs,
        double min_epoch_seconds
    ) {
        metrics_json_out_ = std::move(metrics_json_out);
        nanobench_json_out_ = std::move(nanobench_json_out);
        bench_epochs_ = bench_epochs;
        min_epoch_seconds_ = min_epoch_seconds;
    }

    void set_metrics_output(std::string metrics_json_out) {
        metrics_json_out_ = std::move(metrics_json_out);
    }

    void run_once() {
        if (stage_ == "distance") {
            distance_backend_.compute(
                distance_matrix_,
                core_distances_,
                min_samples_
            );
            return;
        }

        if (stage_ == "mst") {
            minimum_spanning_tree_edges(
                std::span<const double>(distance_matrix_input_.data(), distance_matrix_input_.size()),
                std::span<const double>(core_distances_input_.data(), core_distances_input_.size()),
                N_,
                mst_edges_
            );
            return;
        }

        if (stage_ == "linkage") {
            single_linkage_tree_from_mst_edges(
                std::span<const mst_edge>(mst_edges_input_.data(), mst_edges_input_.size()),
                N_,
                single_linkage_tree_
            );
            return;
        }

        if (stage_ == "select") {
            selection_result_ = select_clusters_from_single_linkage_tree(
                std::span<const single_linkage_row>(single_linkage_tree_input_.data(), single_linkage_tree_input_.size()),
                min_samples_
            );
            return;
        }

        if (stage_ == "full") {
            distance_backend_.compute(
                distance_matrix_,
                core_distances_,
                min_samples_
            );
            minimum_spanning_tree_edges(
                std::span<const double>(distance_matrix_.data(), distance_matrix_.size()),
                std::span<const double>(core_distances_.data(), core_distances_.size()),
                N_,
                mst_edges_
            );
            single_linkage_tree_from_mst_edges_inplace(
                std::span<mst_edge>(mst_edges_.data(), mst_edges_.size()),
                N_,
                single_linkage_tree_
            );
            sqrt_linkage_distances_inplace(
                std::span<single_linkage_row>(single_linkage_tree_.data(), single_linkage_tree_.size())
            );
            selection_result_ = select_clusters_from_single_linkage_tree(
                std::span<const single_linkage_row>(single_linkage_tree_.data(), single_linkage_tree_.size()),
                min_samples_
            );
            return;
        }

        throw std::invalid_argument(
            "HDBSCAN benchmark only implements stages 'distance', 'mst', 'linkage', 'select', and 'full'"
        );
    }

    void keep_alive() const {
        if (stage_ == "distance") {
            ankerl::nanobench::doNotOptimizeAway(distance_matrix_.data());
            ankerl::nanobench::doNotOptimizeAway(distance_matrix_.size());
            ankerl::nanobench::doNotOptimizeAway(core_distances_.data());
            ankerl::nanobench::doNotOptimizeAway(core_distances_.size());
        } else if (stage_ == "mst") {
            ankerl::nanobench::doNotOptimizeAway(mst_edges_.data());
            ankerl::nanobench::doNotOptimizeAway(mst_edges_.size());
        } else if (stage_ == "linkage") {
            ankerl::nanobench::doNotOptimizeAway(single_linkage_tree_.data());
            ankerl::nanobench::doNotOptimizeAway(single_linkage_tree_.size());
        } else if (stage_ == "select" || stage_ == "full") {
            ankerl::nanobench::doNotOptimizeAway(selection_result_.labels.data());
            ankerl::nanobench::doNotOptimizeAway(selection_result_.labels.size());
            ankerl::nanobench::doNotOptimizeAway(selection_result_.probabilities.data());
            ankerl::nanobench::doNotOptimizeAway(selection_result_.probabilities.size());
        }
        ankerl::nanobench::doNotOptimizeAway(min_samples_);
    }

    void write_outputs() const {
        if (stage_ == "distance") {
            hdbscan_metrics::write_hdbscan_distance_metrics(
                metrics_json_out_,
                std::span<const double>(distance_matrix_.data(), distance_matrix_.size()),
                std::span<const double>(core_distances_.data(), core_distances_.size()),
                N_,
                min_samples_
            );
            return;
        }

        if (stage_ == "mst") {
            write_mst_outputs();
            return;
        }

        if (stage_ == "linkage") {
            write_linkage_outputs();
            return;
        }

        if (stage_ == "select" || stage_ == "full") {
            hdbscan_metrics::write_hdbscan_label_probability_metrics(
                metrics_json_out_,
                stage_,
                std::span<const std::int32_t>(selection_result_.labels.data(), selection_result_.labels.size()),
                std::span<const double>(selection_result_.probabilities.data(), selection_result_.probabilities.size()),
                N_,
                min_samples_
            );
            return;
        }
    }

private:
    void write_mst_outputs() const {
        std::vector<double> flat_edges;
        std::vector<double> edge_weights;
        flat_edges.reserve(mst_edges_.size() * 3);
        edge_weights.reserve(mst_edges_.size());

        for (const auto& edge : mst_edges_) {
            flat_edges.push_back(static_cast<double>(edge.current_node));
            flat_edges.push_back(static_cast<double>(edge.next_node));
            flat_edges.push_back(edge.distance);
            edge_weights.push_back(edge.distance);
        }

        hdbscan_metrics::write_hdbscan_mst_metrics(
            metrics_json_out_,
            std::span<const double>(flat_edges.data(), flat_edges.size()),
            std::span<const double>(edge_weights.data(), edge_weights.size()),
            N_,
            min_samples_
        );
    }

    void write_linkage_outputs() const {
        std::vector<double> flat_tree;
        flat_tree.reserve(single_linkage_tree_.size() * 4);

        for (const auto& row : single_linkage_tree_) {
            flat_tree.push_back(static_cast<double>(row.left_node));
            flat_tree.push_back(static_cast<double>(row.right_node));
            flat_tree.push_back(row.distance);
            flat_tree.push_back(static_cast<double>(row.cluster_size));
        }

        hdbscan_metrics::write_hdbscan_linkage_metrics(
            metrics_json_out_,
            std::span<const double>(flat_tree.data(), flat_tree.size()),
            N_,
            min_samples_
        );
    }

public:
    hdbscan_case_common(
        const std::string& stage,
        const std::vector<std::string>& input_bins,
        std::size_t N,
        std::size_t D,
        std::size_t min_samples,
        std::string variant,
        DistanceBackend distance_backend
    )
        : stage_(stage),
          N_(N),
          D_(D),
          min_samples_(min_samples),
          variant_(std::move(variant)),
          distance_backend_(std::move(distance_backend)) {
        if (stage_ != "distance" && stage_ != "mst" && stage_ != "linkage" && stage_ != "select" && stage_ != "full") {
            throw std::invalid_argument(
                "HDBSCAN benchmark only implements stages 'distance', 'mst', 'linkage', 'select', and 'full'"
            );
        }

        const std::size_t expected_inputs = expected_input_count_for_stage(stage_);
        if (input_bins.size() != expected_inputs) {
            throw std::invalid_argument(
                "HDBSCAN benchmark stage '" + stage_ + "' expected "
                + std::to_string(expected_inputs) + " input artifact(s), got "
                + std::to_string(input_bins.size())
            );
        }

        if (stage_ == "mst") {
            if (N_ != 0 && N_ > std::numeric_limits<std::size_t>::max() / N_) {
                throw std::length_error("HDBSCAN distance matrix size overflow");
            }
            distance_matrix_input_ = read_binary_f64(input_bins[0], N_ * N_);
            core_distances_input_ = read_binary_f64(input_bins[1], N_);
        } else if (stage_ == "linkage") {
            mst_edges_input_ = read_mst_edges(input_bins[0], N_);
        } else if (stage_ == "select") {
            single_linkage_tree_input_ = read_single_linkage_tree(input_bins[0], N_);
        }
    }

    static std::size_t expected_input_count_for_stage(const std::string& stage) {
        if (stage == "mst") {
            return 2;
        }
        return 1;
    }

    static std::vector<single_linkage_row> read_single_linkage_tree(
        const std::string& filename,
        std::size_t N
    ) {
        const std::size_t row_count = N == 0 ? 0 : N - 1;
        std::vector<std::int32_t> left(row_count);
        std::vector<std::int32_t> right(row_count);
        std::vector<double> distance(row_count);
        std::vector<std::int32_t> cluster_size(row_count);

        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Error: Could not open file " + filename);
        }

        file.read(
            reinterpret_cast<char*>(left.data()),
            static_cast<std::streamsize>(left.size() * sizeof(std::int32_t))
        );
        file.read(
            reinterpret_cast<char*>(right.data()),
            static_cast<std::streamsize>(right.size() * sizeof(std::int32_t))
        );
        file.read(
            reinterpret_cast<char*>(distance.data()),
            static_cast<std::streamsize>(distance.size() * sizeof(double))
        );
        file.read(
            reinterpret_cast<char*>(cluster_size.data()),
            static_cast<std::streamsize>(cluster_size.size() * sizeof(std::int32_t))
        );

        if (!file) {
            throw std::runtime_error("Error: Could not read expected HDBSCAN linkage data from " + filename);
        }

        std::vector<single_linkage_row> rows;
        rows.reserve(row_count);
        for (std::size_t i = 0; i < row_count; ++i) {
            rows.push_back(single_linkage_row{left[i], right[i], distance[i], cluster_size[i]});
        }
        return rows;
    }

    static std::vector<mst_edge> read_mst_edges(
        const std::string& filename,
        std::size_t N
    ) {
        const std::size_t edge_count = N == 0 ? 0 : N - 1;
        std::vector<std::int32_t> left(edge_count);
        std::vector<std::int32_t> right(edge_count);
        std::vector<double> distance(edge_count);

        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Error: Could not open file " + filename);
        }

        file.read(
            reinterpret_cast<char*>(left.data()),
            static_cast<std::streamsize>(left.size() * sizeof(std::int32_t))
        );
        file.read(
            reinterpret_cast<char*>(right.data()),
            static_cast<std::streamsize>(right.size() * sizeof(std::int32_t))
        );
        file.read(
            reinterpret_cast<char*>(distance.data()),
            static_cast<std::streamsize>(distance.size() * sizeof(double))
        );

        if (!file) {
            throw std::runtime_error("Error: Could not read expected HDBSCAN MST edge data from " + filename);
        }

        std::vector<mst_edge> edges;
        edges.reserve(edge_count);
        for (std::size_t i = 0; i < edge_count; ++i) {
            edges.push_back(mst_edge{left[i], right[i], distance[i]});
        }
        return edges;
    }

    std::string stage_;
    std::size_t N_ = 0;
    std::size_t D_ = 0;
    std::size_t min_samples_ = 0;
    std::string variant_;
    DistanceBackend distance_backend_;
    std::vector<double> distance_matrix_input_;
    std::vector<double> core_distances_input_;
    std::vector<mst_edge> mst_edges_input_;
    std::vector<single_linkage_row> single_linkage_tree_input_;
    hdbscan_aligned_real_vector distance_matrix_;
    hdbscan_aligned_real_vector core_distances_;
    std::vector<mst_edge> mst_edges_;
    std::vector<single_linkage_row> single_linkage_tree_;
    hdbscan_selection_result selection_result_;

    std::string metrics_json_out_;
    std::string nanobench_json_out_;
    std::size_t bench_epochs_ = 0;
    double min_epoch_seconds_ = 0.0;
};
