#pragma once

#include <cstdio>
#include <cstdlib>

#ifndef STDLINALG_PRECONDITION
#define STDLINALG_PRECONDITION(...)                                                 \
  ((__VA_ARGS__) ? void(0)                                                          \
                 : (std::fputs("stdlinalg precondition failed: " #__VA_ARGS__ "\n", \
                               stderr),                                             \
                    std::abort()))
#endif
