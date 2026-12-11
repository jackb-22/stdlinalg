#pragma once

#include <cassert>

#ifndef STDLINALG_PRECONDITION
#define STDLINALG_PRECONDITION(...) assert((__VA_ARGS__))
#endif

// MSVC ignores the standard spelling
#if defined(_MSC_VER)
#define STDLINALG_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#else
#define STDLINALG_NO_UNIQUE_ADDRESS [[no_unique_address]]
#endif
