// SPDX-License-Identifier: MIT
//
// Project-wide macros.

#pragma once

#include <cassert>

// Checks a *Preconditions:* clause from the spec. Active unless NDEBUG is defined,
// i.e. in the `dev`, `debug` and `ci` presets.
//
//   LINALG_PRECONDITION(x.extent(0) == y.extent(0));
#define LINALG_PRECONDITION(...) assert((__VA_ARGS__))
