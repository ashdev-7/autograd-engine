#pragma once

#include "Tensor.hpp"

// free functions — each builds a child node and registers its backward lambda
// operator overloads in Tensor.hpp delegate to these internally

TensorPtr add(const TensorPtr& a, const TensorPtr& b);
TensorPtr sub(const TensorPtr& a, const TensorPtr& b);
TensorPtr mul(const TensorPtr& a, const TensorPtr& b);
TensorPtr div(const TensorPtr& a, const TensorPtr& b);
TensorPtr pow_op(const TensorPtr& a, double exponent);
TensorPtr exp_op(const TensorPtr& a);
TensorPtr log_op(const TensorPtr& a);
TensorPtr relu(const TensorPtr& a);