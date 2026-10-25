cmake_minimum_required(VERSION 3.16)
project(HodgkinHuxleyPlugin)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_BUILD_TYPE Shared)

if(MSVC)
    add_compile_options(/W4 /WX /wd4127)  # Disable warn on empty control
else()
    add_compile_options(-Wall -pedantic -Werror)
endif()

add_library(hodgkin_huxley SHARED "hodgkin_huxley.cpp")
target_include_directories(hodgkin_huxley PRIVATE ../src)
target_link_libraries(hodgkin_huxley PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(hodgkin_huxley PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

add_library(neurofem SHARED "neurofem.cpp")
target_include_directories(neurofem PRIVATE ../src)
target_link_libraries(neurofem PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(neurofem PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

add_library(silif_family SHARED "silif_family.cpp")
target_include_directories(silif_family PRIVATE ../src)
target_link_libraries(silif_family PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(silif_family PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

add_library(lif_soma SHARED "lif_soma.cpp")
target_include_directories(lif_soma PRIVATE ../src)
target_link_libraries(lif_soma PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(lif_soma PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

# SiLIF gets its own plug-in while reusing the already-reviewed graded-input
# and synapse implementation from silif_family.cpp unchanged.
add_library(silif_soma SHARED "silif_soma.cpp" "silif_family.cpp")
target_include_directories(silif_soma PRIVATE ../src)
target_link_libraries(silif_soma PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(silif_soma PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

add_library(adlif_soma SHARED "adlif_soma.cpp")
target_include_directories(adlif_soma PRIVATE ../src)
target_link_libraries(adlif_soma PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(adlif_soma PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
