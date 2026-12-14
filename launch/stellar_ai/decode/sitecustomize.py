"""Install a lazy vLLM GPUModelRunner import hook only for this benchmark's servers."""
import os
if os.environ.get("FUSION_DECODE_DIR"):
    import sys
    from importlib.machinery import PathFinder

    class _FusionRunnerHook:
        def find_spec(self, fullname, path, target=None):
            if fullname != "vllm.v1.worker.gpu_model_runner":
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None:
                return spec
            orig = spec.loader.exec_module
            def instrument(module):
                orig(module)
                from fusion_decode import install
                install(module)
            spec.loader.exec_module = instrument
            return spec

    sys.meta_path.insert(0, _FusionRunnerHook())
