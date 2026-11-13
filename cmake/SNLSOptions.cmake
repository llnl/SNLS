option(USE_BATCH_SOLVERS "Build library with batch solvers which require the RAJA Portability Suite" OFF)

option(USE_RAJA_ONLY "Build SNLS with RAJA ONLY and not the rest of the RAJA Portability Suite" OFF)

option(USE_LAPACK "Build SNLS with LAPACK support" OFF)

option(ENABLE_TESTS "Enable tests" OFF)

option(ENABLE_GTEST "Enable gtest" OFF)

option(ENABLE_FRUIT "Enable fruit" OFF)

option(ENABLE_CUDA "Enable CUDA" OFF)

option(ENABLE_OPENMP "Enable openmp" OFF)

option(ENABLE_PACK_VECTOR_MATH "Let the pack type's exp/log/pow use the compiler's vector math library (CPU builds with Clang on Linux: -fveclib=libmvec -fno-math-errno, also applied to codes using SNLS)" OFF)
