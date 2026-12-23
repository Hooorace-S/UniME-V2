from pathlib import Path


def main() -> None:
    """Compile the local SM120a sources and place the two extensions beside their Python adapters."""
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import (
        CUDA_HOME,
        BuildExtension,
        CUDAExtension,
        include_paths,
    )

    if CUDA_HOME is None or torch.version.cuda is None:
        raise RuntimeError(
            "Building SageAttention requires CUDA-enabled PyTorch and a CUDA toolkit with nvcc."
        )
    root = Path(__file__).resolve().parent
    package = root / "unime_sage_stream_fixed"
    package_name = (
        f"{__package__}.unime_sage_stream_fixed"
        if __package__
        else "unime_sage_stream_fixed"
    )
    sources = {
        "_fused": [root / "csrc/fused/pybind.cpp", root / "csrc/fused/fused.cu"],
        "_qattn_sm89": [
            root / "csrc/qattn/pybind_sm89.cpp",
            *sorted((root / "csrc/qattn").glob("sm89_*.cu")),
        ],
    }
    # CUDA 13 places Thrust, CUB, and libcu++ under a separate include/cccl directory.
    cccl_include_dirs = [
        str(Path(path) / "cccl")
        for path in include_paths("cuda")
        if (Path(path) / "cccl").is_dir()
    ]
    cxx_flags = ["-O3", "-DENABLE_BF16"]
    nvcc_flags = [
        "-O3",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "--use_fast_math",
        "--threads=2",
        "-diag-suppress=174",
        "-gencode",
        "arch=compute_120a,code=sm_120a",
    ]
    extensions = [
        CUDAExtension(
            name=f"{package_name}.{name}",
            sources=[str(path) for path in paths],
            include_dirs=cccl_include_dirs.copy(),
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        )
        for name, paths in sources.items()
    ]

    class LocalBuildExtension(BuildExtension):
        """Give each extension its own intermediate-object directory."""

        def build_extension(self, ext) -> None:
            original = self.build_temp
            self.build_temp = str(Path(original) / ext.name.rsplit(".", 1)[-1])
            try:
                super().build_extension(ext)
            finally:
                self.build_temp = original

    setup(
        name="unimev2-local-sage",
        version="2.2.0",
        packages=[package_name],
        package_dir={package_name: str(package)},
        ext_modules=extensions,
        cmdclass={"build_ext": LocalBuildExtension},
        script_args=[
            "build_ext",
            "--inplace",
            "--build-temp",
            str(root / "build/temp"),
            "--build-lib",
            str(root / "build/lib"),
        ],
    )


if __name__ == "__main__":
    main()
