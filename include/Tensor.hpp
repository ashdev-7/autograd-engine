#pragma once

#include <vector>
#include <memory>
#include <functional>
#include <string>
#include <unordered_set>

struct TensorNode {

    std::string nodeId;
    std::string nodeType;
    std::string op;

    std::vector<double> data;
    std::vector<double> grad;

    std::vector<std::shared_ptr<TensorNode>> inputs;
    std::vector<std::weak_ptr<TensorNode>>   parents;

    std::function<void()> backwardFn;
    bool requiresGrad;

    explicit TensorNode(double scalarValue,
                        bool requiresGrad = true,
                        std::string nodeType = "Leaf",
                        std::string op = "Leaf");

    explicit TensorNode(std::vector<double> dataValues,
                        bool requiresGrad = true,
                        std::string nodeType = "Leaf",
                        std::string op = "Leaf");

    void zeroGrad();
    void seedGrad(double v);
};

using TensorPtr = std::shared_ptr<TensorNode>;

void backward(const TensorPtr& root);

TensorPtr operator+(const TensorPtr& a, const TensorPtr& b);
TensorPtr operator-(const TensorPtr& a, const TensorPtr& b);
TensorPtr operator*(const TensorPtr& a, const TensorPtr& b);
TensorPtr operator/(const TensorPtr& a, const TensorPtr& b);