cmake_minimum_required(VERSION 3.16)
project(svcolor_easycolor_viewer LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(OpenGL_GL_PREFERENCE GLVND)
find_package(Eigen3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io)

set(SVBA_VIEWER_DEPS "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/viewer" CACHE PATH "Directory containing imgui and glad")
set(IMGUI_DIR ${SVBA_VIEWER_DEPS}/imgui)
set(GLAD_DIR ${SVBA_VIEWER_DEPS}/glad)
if(NOT EXISTS "${IMGUI_DIR}/imgui.cpp" OR NOT EXISTS "${GLAD_DIR}/src/glad.c")
    message(FATAL_ERROR "Set SVBA_VIEWER_DEPS to a directory with imgui and glad. See docs/setup.md.")
endif()
add_library(glad STATIC ${GLAD_DIR}/src/glad.c)
target_include_directories(glad PUBLIC ${GLAD_DIR}/include)
add_library(imgui STATIC
    ${IMGUI_DIR}/imgui.cpp ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/imgui_demo.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui PUBLIC ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)

add_executable(svcolor_easycolor_viewer main.cpp src/pose_visualizer.cpp)
target_include_directories(svcolor_easycolor_viewer PRIVATE include ${PCL_INCLUDE_DIRS})
target_link_directories(svcolor_easycolor_viewer PRIVATE ${PCL_LIBRARY_DIRS})
target_compile_options(svcolor_easycolor_viewer PRIVATE ${PCL_DEFINITIONS})
target_link_libraries(svcolor_easycolor_viewer PRIVATE Eigen3::Eigen ${PCL_LIBRARIES}
                      glfw OpenGL::GL glad imgui)
