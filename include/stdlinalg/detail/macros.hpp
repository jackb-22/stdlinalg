#pragma once

#include <cassert>

#ifndef STDLINALG_PRECONDITION
#define STDLINALG_PRECONDITION(...) assert((__VA_ARGS__))
#endif

// Lets an empty data member (such as std::default_accessor) take up no space. MSVC accepts the
// standard [[no_unique_address]] but ignores it for ABI reasons, and honours only its own
// spelling.
#if defined(_MSC_VER)
#define STDLINALG_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#else
#define STDLINALG_NO_UNIQUE_ADDRESS [[no_unique_address]]
#endif
