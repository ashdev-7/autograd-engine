#include "Ops.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>

using namespace std;

// ── helper — builds a new node and wires up parent back-references ────────────

static TensorPtr makeNode(double value,
                          const string& nodeType,
                          const string& op,
                          vector<TensorPtr> inputs) {
    auto node = make_shared<TensorNode>(value, true, nodeType, op);
    node->inputs = move(inputs);
    for (auto& inp : node->inputs) {
        inp->parents.push_back(node);
    }
    return node;
}

// ── add ───────────────────────────────────────────────────────────────────────

TensorPtr add(const TensorPtr& a, const TensorPtr& b) {
    auto out = makeNode(a->data[0] + b->data[0], "Op", "Add", {a, b});
    out->backwardFn = [a, b, out]() {
        if (a->requiresGrad) a->grad[0] += out->grad[0];
        if (b->requiresGrad) b->grad[0] += out->grad[0];
    };
    return out;
}

// ── sub ───────────────────────────────────────────────────────────────────────

TensorPtr sub(const TensorPtr& a, const TensorPtr& b) {
    auto out = makeNode(a->data[0] - b->data[0], "Op", "Sub", {a, b});
    out->backwardFn = [a, b, out]() {
        if (a->requiresGrad) a->grad[0] += out->grad[0];
        if (b->requiresGrad) b->grad[0] -= out->grad[0];
    };
    return out;
}

// ── mul ───────────────────────────────────────────────────────────────────────

TensorPtr mul(const TensorPtr& a, const TensorPtr& b) {
    auto out = makeNode(a->data[0] * b->data[0], "Op", "Mul", {a, b});
    out->backwardFn = [a, b, out]() {
        if (a->requiresGrad) a->grad[0] += b->data[0] * out->grad[0];
        if (b->requiresGrad) b->grad[0] += a->data[0] * out->grad[0];
    };
    return out;
}

// ── div ───────────────────────────────────────────────────────────────────────
// guard: if b->data[0] is zero we throw rather than produce inf/nan

TensorPtr div(const TensorPtr& a, const TensorPtr& b) {
    if (b->data[0] == 0.0)
        throw runtime_error("div: division by zero");

    double inv = 1.0 / b->data[0];
    auto out = makeNode(a->data[0] * inv, "Op", "Div", {a, b});
    out->backwardFn = [a, b, out, inv]() {
        if (a->requiresGrad) a->grad[0] += inv * out->grad[0];
        if (b->requiresGrad) b->grad[0] -= (a->data[0] * inv * inv) * out->grad[0];
    };
    return out;
}

// ── pow ───────────────────────────────────────────────────────────────────────

TensorPtr pow_op(const TensorPtr& a, double exponent) {
    double val = pow(a->data[0], exponent);
    auto out = makeNode(val, "Op", "Pow", {a});
    out->backwardFn = [a, out, exponent]() {
        if (a->requiresGrad)
            a->grad[0] += exponent * pow(a->data[0], exponent - 1.0) * out->grad[0];
    };
    return out;
}

// ── exp ───────────────────────────────────────────────────────────────────────
// clamp input to [-500, 500] to prevent overflow on exp()

TensorPtr exp_op(const TensorPtr& a) {
    double clamped = max(-500.0, min(500.0, a->data[0]));
    double val = exp(clamped);
    auto out = makeNode(val, "Op", "Exp", {a});
    out->backwardFn = [a, out]() {
        if (a->requiresGrad) a->grad[0] += out->data[0] * out->grad[0];
    };
    return out;
}

// ── log ───────────────────────────────────────────────────────────────────────
// guard: log of zero or negative is undefined

TensorPtr log_op(const TensorPtr& a) {
    if (a->data[0] <= 0.0)
        throw runtime_error("log_op: input must be strictly positive");

    double val = log(a->data[0]);
    auto out = makeNode(val, "Op", "Log", {a});
    out->backwardFn = [a, out]() {
        if (a->requiresGrad) a->grad[0] += (1.0 / a->data[0]) * out->grad[0];
    };
    return out;
}

// ── relu ──────────────────────────────────────────────────────────────────────
// forward: max(0, x)
// backward: 1 if x > 0, else 0 — gradient dies for negative inputs

TensorPtr relu(const TensorPtr& a) {
    double val = max(0.0, a->data[0]);
    auto out = makeNode(val, "Activation", "ReLU", {a});
    out->backwardFn = [a, out]() {
        if (a->requiresGrad)
            a->grad[0] += (a->data[0] > 0.0 ? 1.0 : 0.0) * out->grad[0];
    };
    return out;
}

// ── operator overloads — delegate to named functions ─────────────────────────

TensorPtr operator+(const TensorPtr& a, const TensorPtr& b) { return add(a, b); }
TensorPtr operator-(const TensorPtr& a, const TensorPtr& b) { return sub(a, b); }
TensorPtr operator*(const TensorPtr& a, const TensorPtr& b) { return mul(a, b); }
TensorPtr operator/(const TensorPtr& a, const TensorPtr& b) { return div(a, b); }