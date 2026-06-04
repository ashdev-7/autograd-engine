#include "Tensor.hpp"
#include <algorithm>
#include <unordered_set>
#include <stdexcept>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <atomic>

using namespace std;

// ── node ID generation ────────────────────────────────────────────────────────

static string generateNodeId() {
    static atomic<int> counter{0};
    return "node_" + to_string(++counter);
}

// ── scalar constructor ────────────────────────────────────────────────────────

TensorNode::TensorNode(double scalarValue,
                       bool requiresGrad_,
                       string nodeType_,
                       string op_)
    : nodeId(generateNodeId())
    , nodeType(move(nodeType_))
    , op(move(op_))
    , data({scalarValue})
    , grad({0.0})
    , requiresGrad(requiresGrad_)
{}

// ── vector constructor ────────────────────────────────────────────────────────

TensorNode::TensorNode(vector<double> dataValues,
                       bool requiresGrad_,
                       string nodeType_,
                       string op_)
    : nodeId(generateNodeId())
    , nodeType(move(nodeType_))
    , op(move(op_))
    , data(move(dataValues))
    , grad(data.size(), 0.0)
    , requiresGrad(requiresGrad_)
{}

// ── gradient utilities ────────────────────────────────────────────────────────

void TensorNode::zeroGrad() {
    fill(grad.begin(), grad.end(), 0.0);
}

void TensorNode::seedGrad(double v) {
    if (grad.empty()) grad.resize(data.size(), 0.0);
    grad[0] = v;
}

// ── topological sort ──────────────────────────────────────────────────────────
// builds an ordered list starting from the loss node
// each node appears after all nodes that depend on it
// unordered_set tracks visited nodes by raw pointer to avoid revisits

static void topoSort(const TensorPtr& node,
                     unordered_set<TensorNode*>& visited,
                     vector<TensorPtr>& order) {

    if (!node || !node->requiresGrad) return;
    if (visited.count(node.get())) return;

    visited.insert(node.get());

    for (const auto& input : node->inputs) {
        topoSort(input, visited, order);
    }

    order.push_back(node);
}

// ── backward ─────────────────────────────────────────────────────────────────
// seeds the loss node gradient, sorts the graph, fires lambdas in reverse

void backward(const TensorPtr& root) {
    vector<TensorPtr> order;
    unordered_set<TensorNode*> visited;

    topoSort(root, visited, order);
    root->seedGrad(1.0);

    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        if ((*it)->backwardFn) {
            (*it)->backwardFn();
        }
    }
}