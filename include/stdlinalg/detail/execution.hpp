#pragma once

#include <execution>
#include <type_traits>

namespace stdlinalg::detail {

template <class T>
concept execution_policy = std::is_execution_policy_v<std::remove_cvref_t<T>>;

}  // namespace stdlinalg::detail
