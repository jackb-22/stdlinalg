// The scaled sum of squares in this file is a translation of the reference BLAS function DNRM2
// as distributed with LAPACK (BLAS/SRC/dnrm2.f90, by Edward Anderson, Lockheed Martin, 2016;
// E. Anderson, "Algorithm 978: Safe Scaling in the Level 1 BLAS", ACM Trans. Math. Softw. 44(1),
// 2017). LAPACK is distributed under the following license:
//
// Copyright (c) 1992-2025 The University of Tennessee and The University
//                         of Tennessee Research Foundation.  All rights
//                         reserved.
// Copyright (c) 2000-2025 The University of California Berkeley. All
//                         rights reserved.
// Copyright (c) 2006-2025 The University of Colorado Denver.  All rights
//                         reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
// - Redistributions of source code must retain the above copyright
//   notice, this list of conditions and the following disclaimer.
//
// - Redistributions in binary form must reproduce the above copyright
//   notice, this list of conditions and the following disclaimer listed
//   in this license in the documentation and/or other materials
//   provided with the distribution.
//
// - Neither the name of the copyright holders nor the names of its
//   contributors may be used to endorse or promote products derived from
//   this software without specific prior written permission.
//
// The copyright holders provide no reassurances that the source code
// provided does not infringe any patent, copyright, or any other
// intellectual property rights of third parties.  The copyright holders
// disclaim any liability to any recipient for claims brought against
// recipient by any third party for infringement of that parties
// intellectual property rights.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#pragma once

#include <stdlinalg/detail/precision.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>

namespace stdlinalg::detail {

// Blue's algorithm, as in reference BLAS xNRM2 (Anderson, ACM TOMS 44(1), 2017)
template <class T>
struct sum_of_squares {
  using L = std::numeric_limits<T>;
  static_assert(L::radix == 2);
  static inline const T tsml = std::ldexp(T(1), int(std::ceil((L::min_exponent - 1) / 2.0)));
  static inline const T tbig =
      std::ldexp(T(1), int(std::floor((L::max_exponent - L::digits + 1) / 2.0)));
  static inline const T ssml =
      std::ldexp(T(1), -int(std::floor((L::min_exponent - L::digits) / 2.0)));
  static inline const T sbig =
      std::ldexp(T(1), -int(std::ceil((L::max_exponent + L::digits - 1) / 2.0)));

  T big{}, med{}, sml{};

  void add(T a) {
    if (a > tbig) {
      big += (a * sbig) * (a * sbig);
    } else if (a < tsml) {
      sml += (a * ssml) * (a * ssml);
    } else {
      med += a * a;
    }
  }

  T root() const {
    if (big > 0) {
      return std::sqrt(big + med * sbig * sbig) / sbig;
    }
    if (sml > 0 && med == 0) {
      return std::sqrt(sml) / ssml;
    }
    if (sml > 0) {
      T a = std::sqrt(med), b = std::sqrt(sml) / ssml;
      T lo = std::min(a, b), hi = std::max(a, b);
      return hi * std::sqrt(1 + (lo / hi) * (lo / hi));
    }
    return std::sqrt(med);
  }
};

}  // namespace stdlinalg::detail
