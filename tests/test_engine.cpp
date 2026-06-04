#include "Tensor.hpp"
#include "Ops.hpp"
#include <iostream>
#include <cassert>
#include <cmath>
#include <stdexcept>

using namespace std;

// ── tiny assert helper ────────────────────────────────────────────────────────

static void check(bool condition, const string& label) {
    if (condition) {
        cout << "  PASS  " << label << "\n";
    } else {
        cout << "  FAIL  " << label << "\n";
    }
}

static void checkNear(double a, double b, const string& label, double tol = 1e-9) {
    check(fabs(a - b) < tol, label);
}

// ── construction ─────────────────────────────────────────────────────────────

static void testConstruction() {
    cout << "\n[construction]\n";

    auto s = make_shared<TensorNode>(3.0);
    checkNear(s->data[0], 3.0, "scalar value stored correctly");
    checkNear(s->grad[0], 0.0, "scalar grad initialised to zero");
    check(s->requiresGrad, "requiresGrad defaults to true");
    check(!s->nodeId.empty(), "nodeId is non-empty");
    check(s->op == "Leaf", "leaf op label correct");

    auto frozen = make_shared<TensorNode>(1.0, false);
    check(!frozen->requiresGrad, "requiresGrad=false respected");

    auto vec = make_shared<TensorNode>(vector<double>{1.0, 2.0, 3.0});
    check(vec->data.size() == 3, "vector data size correct");
    check(vec->grad.size() == 3, "vector grad size matches data");
}

// ── add ───────────────────────────────────────────────────────────────────────

static void testAdd() {
    cout << "\n[add]\n";

    auto a = make_shared<TensorNode>(2.0);
    auto b = make_shared<TensorNode>(3.0);
    auto c = add(a, b);

    checkNear(c->data[0], 5.0, "forward: 2 + 3 = 5");

    backward(c);
    checkNear(a->grad[0], 1.0, "backward: da = 1");
    checkNear(b->grad[0], 1.0, "backward: db = 1");
}

// ── sub ───────────────────────────────────────────────────────────────────────

static void testSub() {
    cout << "\n[sub]\n";

    auto a = make_shared<TensorNode>(5.0);
    auto b = make_shared<TensorNode>(3.0);
    auto c = sub(a, b);

    checkNear(c->data[0], 2.0, "forward: 5 - 3 = 2");

    backward(c);
    checkNear(a->grad[0],  1.0, "backward: da =  1");
    checkNear(b->grad[0], -1.0, "backward: db = -1");
}

// ── mul ───────────────────────────────────────────────────────────────────────

static void testMul() {
    cout << "\n[mul]\n";

    auto a = make_shared<TensorNode>(4.0);
    auto b = make_shared<TensorNode>(3.0);
    auto c = mul(a, b);

    checkNear(c->data[0], 12.0, "forward: 4 * 3 = 12");

    backward(c);
    checkNear(a->grad[0], 3.0, "backward: da = b = 3");
    checkNear(b->grad[0], 4.0, "backward: db = a = 4");
}

// ── div ───────────────────────────────────────────────────────────────────────

static void testDiv() {
    cout << "\n[div]\n";

    auto a = make_shared<TensorNode>(6.0);
    auto b = make_shared<TensorNode>(2.0);
    auto c = div(a, b);

    checkNear(c->data[0], 3.0, "forward: 6 / 2 = 3");

    backward(c);
    checkNear(a->grad[0],  0.5,   "backward: da = 1/b = 0.5");
    checkNear(b->grad[0], -1.5,   "backward: db = -a/b^2 = -1.5");

    // division by zero must throw
    auto zero = make_shared<TensorNode>(0.0);
    bool threw = false;
    try { div(a, zero); } catch (const runtime_error&) { threw = true; }
    check(threw, "div by zero throws runtime_error");
}

// ── pow ───────────────────────────────────────────────────────────────────────

static void testPow() {
    cout << "\n[pow]\n";

    auto a = make_shared<TensorNode>(3.0);
    auto c = pow_op(a, 3.0);

    checkNear(c->data[0], 27.0, "forward: 3^3 = 27");

    backward(c);
    // d/dx x^3 = 3x^2 = 3*9 = 27
    checkNear(a->grad[0], 27.0, "backward: da = 3 * 3^2 = 27");
}

// ── exp ───────────────────────────────────────────────────────────────────────

static void testExp() {
    cout << "\n[exp]\n";

    auto a = make_shared<TensorNode>(1.0);
    auto c = exp_op(a);

    checkNear(c->data[0], exp(1.0), "forward: e^1 = e");

    backward(c);
    checkNear(a->grad[0], exp(1.0), "backward: da = e^1");

    // overflow clamp — should not produce inf
    auto large = make_shared<TensorNode>(9999.0);
    auto clamped = exp_op(large);
    check(isfinite(clamped->data[0]), "exp clamp prevents inf on large input");
}

// ── log ───────────────────────────────────────────────────────────────────────

static void testLog() {
    cout << "\n[log]\n";

    auto a = make_shared<TensorNode>(exp(1.0));
    auto c = log_op(a);

    checkNear(c->data[0], 1.0, "forward: log(e) = 1");

    backward(c);
    checkNear(a->grad[0], 1.0 / exp(1.0), "backward: da = 1/e");

    // log of zero must throw
    auto zero = make_shared<TensorNode>(0.0);
    bool threw = false;
    try { log_op(zero); } catch (const runtime_error&) { threw = true; }
    check(threw, "log(0) throws runtime_error");

    // log of negative must throw
    auto neg = make_shared<TensorNode>(-1.0);
    threw = false;
    try { log_op(neg); } catch (const runtime_error&) { threw = true; }
    check(threw, "log(-1) throws runtime_error");
}

// ── relu ──────────────────────────────────────────────────────────────────────

static void testRelu() {
    cout << "\n[relu]\n";

    auto pos = make_shared<TensorNode>(3.0);
    auto rp  = relu(pos);
    checkNear(rp->data[0], 3.0, "forward: relu(3) = 3");
    backward(rp);
    checkNear(pos->grad[0], 1.0, "backward: grad passes through positive");

    auto neg = make_shared<TensorNode>(-2.0);
    auto rn  = relu(neg);
    checkNear(rn->data[0], 0.0, "forward: relu(-2) = 0");
    backward(rn);
    checkNear(neg->grad[0], 0.0, "backward: grad dies on negative input");
}

// ── chained graph ─────────────────────────────────────────────────────────────
// z = (a * b) + (a * b) — same node used twice, gradients must accumulate

static void testGradAccumulation() {
    cout << "\n[grad accumulation]\n";

    auto a  = make_shared<TensorNode>(2.0);
    auto b  = make_shared<TensorNode>(3.0);
    auto m1 = mul(a, b);
    auto m2 = mul(a, b);
    auto z  = add(m1, m2);

    backward(z);
    // dz/da = b + b = 6
    checkNear(a->grad[0], 6.0, "grad accumulates correctly across two uses of a");
    checkNear(b->grad[0], 4.0, "grad accumulates correctly across two uses of b");
}

// ── deep chain ────────────────────────────────────────────────────────────────
// loss = relu(exp(log(x))) — forward should round-trip x, grad should be 1

static void testDeepChain() {
    cout << "\n[deep chain]\n";

    auto x    = make_shared<TensorNode>(2.0);
    auto logx = log_op(x);
    auto elogx = exp_op(logx);
    auto out  = relu(elogx);

    checkNear(out->data[0], 2.0, "forward round-trip: relu(exp(log(2))) = 2");

    backward(out);
    checkNear(x->grad[0], 1.0, "backward deep chain: dx = 1.0", 1e-6);
}

// ── frozen node ───────────────────────────────────────────────────────────────

static void testFrozenNode() {
    cout << "\n[frozen node]\n";

    auto frozen = make_shared<TensorNode>(4.0, false);
    auto active = make_shared<TensorNode>(3.0, true);
    auto out    = mul(frozen, active);

    backward(out);
    checkNear(frozen->grad[0], 0.0, "frozen node receives no gradient");
    checkNear(active->grad[0], 4.0, "active node grad = frozen value");
}

// ── telemetry fields ──────────────────────────────────────────────────────────

static void testTelemetry() {
    cout << "\n[telemetry]\n";

    auto a = make_shared<TensorNode>(1.0, true, "Weight", "Leaf");
    auto b = make_shared<TensorNode>(2.0, true, "Input",  "Leaf");
    auto c = add(a, b);

    check(a->nodeType == "Weight",  "nodeType preserved on leaf");
    check(c->op       == "Add",     "op label set on add node");
    check(c->nodeType == "Op",      "nodeType set on op node");
    check(!c->nodeId.empty(),       "nodeId non-empty on op node");
}

// ── entry point ───────────────────────────────────────────────────────────────

int main() {
    cout << "=== autograd engine test suite ===\n";

    testConstruction();
    testAdd();
    testSub();
    testMul();
    testDiv();
    testPow();
    testExp();
    testLog();
    testRelu();
    testGradAccumulation();
    testDeepChain();
    testFrozenNode();
    testTelemetry();

    cout << "\n=== done ===\n";
    return 0;
}  