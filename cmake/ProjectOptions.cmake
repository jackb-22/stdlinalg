# Shared build settings for everything we compile ourselves (tests, header checks).
# Link `stdlinalg::options` PRIVATE-ly; it never leaks to library consumers.
add_library(stdlinalg_options INTERFACE)
add_library(stdlinalg::options ALIAS stdlinalg_options)

if(MSVC)
  target_compile_options(stdlinalg_options INTERFACE /W4 /permissive- /utf-8)
  if(STDLINALG_WARNINGS_AS_ERRORS)
    target_compile_options(stdlinalg_options INTERFACE /WX)
  endif()
else()
  target_compile_options(stdlinalg_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow
                                                     -Wconversion -Wnon-virtual-dtor)
  if(STDLINALG_WARNINGS_AS_ERRORS)
    target_compile_options(stdlinalg_options INTERFACE -Werror)
  endif()
endif()

if(STDLINALG_SANITIZE)
  if(MSVC)
    message(WARNING "STDLINALG_SANITIZE is ignored on MSVC")
  else()
    set(_san -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_compile_options(stdlinalg_options INTERFACE ${_san})
    target_link_options(stdlinalg_options INTERFACE ${_san})
  endif()
endif()
