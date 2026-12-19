# koi_generate: Koi's generated files for a CMake target (M28).
#
#   include(<koi>/share/koi/cmake/KoiGenerate.cmake)
#   add_library(mylib a.c b.c)
#   koi_generate(mylib SOURCES a.c b.c
#                [OUTPUT_DIR dir]          # default ${CMAKE_CURRENT_BINARY_DIR}/koi
#                [BACKENDS webgpu,vulkan]  # koicc --koi-backends (default: every backend)
#                [OPTIONS flag...])        # more flags for koicc
#
# With koicc (KOI_KOICC, else koicc on the PATH), the target gets
# OUTPUT_DIR/<name>.koi.c for each source and OUTPUT_DIR/koi-link.c, which
# `koicc --koi-emit` regenerates when a source or anything it includes
# changes. The sources are given to koicc as written here, relative to
# this directory, and compiled by the target's own compiler as usual; the
# target's include directories, definitions and C standard are passed on.
#
# Without koicc, the generated files already in OUTPUT_DIR are used as they
# are. An OUTPUT_DIR in the source tree, kept in version control or in
# source releases, lets anyone build the project with any C compiler.
#
# The target also needs koi.h (KOI_INCLUDE_DIR, which defaults to koicc's)
# and, once per program, the runtime: share/koi/koi.c (koi.m on macOS with
# Metal).

include_guard(GLOBAL)

if(NOT DEFINED KOI_KOICC)
  find_program(KOI_KOICC koicc)
endif()
if(KOI_KOICC AND NOT KOI_INCLUDE_DIR)
  get_filename_component(_koi_bin "${KOI_KOICC}" DIRECTORY)
  get_filename_component(_koi_inc "${_koi_bin}/../include" ABSOLUTE)
  if(EXISTS "${_koi_inc}/koi.h")
    set(KOI_INCLUDE_DIR "${_koi_inc}" CACHE PATH "The directory with koi.h")
  endif()
endif()

function(koi_generate target)
  cmake_parse_arguments(PARSE_ARGV 1 KG "" "OUTPUT_DIR;BACKENDS" "SOURCES;OPTIONS")
  if(KG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "koi_generate: unknown arguments ${KG_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT KG_SOURCES)
    message(FATAL_ERROR "koi_generate(${target}): no SOURCES")
  endif()
  if(NOT KG_OUTPUT_DIR)
    set(KG_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/koi")
  endif()
  get_filename_component(dir "${KG_OUTPUT_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
  set(outs "${dir}/koi-link.c")
  set(deps "")
  foreach(src IN LISTS KG_SOURCES)
    get_filename_component(name "${src}" NAME_WE)
    list(APPEND outs "${dir}/${name}.koi.c")
    get_filename_component(abs "${src}" ABSOLUTE)
    list(APPEND deps "${abs}")
  endforeach()

  if(KOI_KOICC)
    set(inc "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>")
    set(def "$<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS>")
    set(std "$<TARGET_PROPERTY:${target},C_STANDARD>")
    set(backends "")
    if(KG_BACKENDS)
      string(REPLACE ";" "," b "${KG_BACKENDS}")
      set(backends "--koi-backends=${b}")
    endif()
    file(MAKE_DIRECTORY "${dir}")
    add_custom_command(
      OUTPUT ${outs}
      COMMAND "${KOI_KOICC}" "--koi-emit=${dir}" -MMD -MF "${dir}/koi-link.d" ${backends}
              "$<$<BOOL:${std}>:-std=c${std}>"
              "$<$<BOOL:${inc}>:-I$<JOIN:${inc},;-I>>"
              "$<$<BOOL:${def}>:-D$<JOIN:${def},;-D>>"
              ${KG_OPTIONS} ${KG_SOURCES}
      DEPENDS ${deps} "${KOI_KOICC}"
      DEPFILE "${dir}/koi-link.d"
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      COMMAND_EXPAND_LISTS VERBATIM
      COMMENT "Generating the Koi code of ${target}")
  else()
    foreach(out IN LISTS outs)
      if(NOT EXISTS "${out}")
        message(FATAL_ERROR "koi_generate(${target}): ${out} is missing, and there is no koicc to generate it "
                            "(set KOI_KOICC)")
      endif()
    endforeach()
  endif()
  target_sources(${target} PRIVATE ${outs})
  if(KOI_INCLUDE_DIR)
    target_include_directories(${target} PRIVATE "${KOI_INCLUDE_DIR}")
  endif()
endfunction()
