#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "Tensor.hpp"
#include "Ops.hpp"

using namespace std;
namespace py = pybind11;

PYBIND11_MODULE(autograd, m) {
    m.doc() = "C++ autograd engine";

    py::class_<TensorNode, TensorPtr>(m, "Tensor")

        // ── constructors ──────────────────────────────────────────────────────
        .def(py::init([](double val, bool requiresGrad) {
            return make_shared<TensorNode>(val, requiresGrad, "Input", "Leaf");
        }), py::arg("val"), py::arg("requires_grad") = true)

        .def(py::init([](vector<double> vals, bool requiresGrad) {
            return make_shared<TensorNode>(move(vals), requiresGrad, "Input", "Leaf");
        }), py::arg("vals"), py::arg("requires_grad") = true)

        // ── data accessors ────────────────────────────────────────────────────
        .def_property_readonly("value", [](const TensorPtr& self) {
            return self->data.size() == 1 ? self->data[0] : self->data[0];
        })
        .def_property_readonly("data", [](const TensorPtr& self) {
            return self->data;
        })
        .def_property_readonly("grad", [](const TensorPtr& self) {
            return self->grad;
        })

        // ── telemetry accessors ───────────────────────────────────────────────
        .def_property_readonly("node_id",   [](const TensorPtr& self) { return self->nodeId; })
        .def_property_readonly("node_type", [](const TensorPtr& self) { return self->nodeType; })
        .def_property_readonly("op",        [](const TensorPtr& self) { return self->op; })

        // ── gradient controls ─────────────────────────────────────────────────
        .def("zero_grad", [](const TensorPtr& self) { self->zeroGrad(); })
        .def("backward",  [](const TensorPtr& self) { backward(self); })

        // ── node type setter — lets Python label weights, losses, etc ─────────
        .def("set_node_type", [](const TensorPtr& self, const string& t) {
            self->nodeType = t;
        })

        // ── math ops — mirrors PyTorch syntax ────────────────────────────────
        .def("__add__", [](const TensorPtr& a, const TensorPtr& b) { return add(a, b); })
        .def("__sub__", [](const TensorPtr& a, const TensorPtr& b) { return sub(a, b); })
        .def("__mul__", [](const TensorPtr& a, const TensorPtr& b) { return mul(a, b); })
        .def("__truediv__", [](const TensorPtr& a, const TensorPtr& b) { return div(a, b); })

        .def("pow",  [](const TensorPtr& a, double exp) { return pow_op(a, exp); })
        .def("exp",  [](const TensorPtr& a) { return exp_op(a); })
        .def("log",  [](const TensorPtr& a) { return log_op(a); })
        .def("relu", [](const TensorPtr& a) { return relu(a); })

        // ── repr ──────────────────────────────────────────────────────────────
        .def("__repr__", [](const TensorPtr& self) {
            return "Tensor(value=" + to_string(self->data[0]) +
                   ", grad=" + to_string(self->grad[0]) +
                   ", op=" + self->op + ")";
        });
}