#pragma once

#include <cassert>

#ifndef STDLINALG_PRECONDITION
#define STDLINALG_PRECONDITION(...) assert((__VA_ARGS__))
#endif
