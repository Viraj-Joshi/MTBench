from rl_games.common.algo_observer import AlgoObserver

from isaacgymenvs.utils.utils import retry
from isaacgymenvs.utils.reformat import omegaconf_to_dict


class WandbAlgoObserver(AlgoObserver):
    """Need this to propagate the correct experiment name after initialization."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def before_init(self, base_name, config, experiment_name):
        """
        Must call initialization of Wandb before RL-games summary writer is initialized, otherwise
        sync_tensorboard does not work.
        """

        import os
        os.environ.setdefault("WANDB_DISABLE_SERVICE", "true")
        import wandb
        # Compatibility shim for wandb<0.16 against newer W&B GraphQL servers where
        # `ProbeServerSettings` returns `{"ServerSettingsType": None}`
        try:
            from wandb.sdk.internal import internal_api as _wandb_internal_api
            _orig_ssi = _wandb_internal_api.Api.server_settings_introspection
            if not getattr(_orig_ssi, "_mtbench_patched", False):
                def _safe_ssi(api_self):
                    try:
                        return _orig_ssi(api_self)
                    except Exception:
                        api_self._server_settings_type = []
                _safe_ssi._mtbench_patched = True
                _wandb_internal_api.Api.server_settings_introspection = _safe_ssi
        except Exception:
            pass

        wandb_unique_id = f"uid_{experiment_name}"
        print(f"Wandb using unique id {wandb_unique_id}")

        cfg = self.cfg

        # this can fail occasionally, so we try a couple more times
        @retry(3, exceptions=(Exception,))
        def init_wandb():
            wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity or None,
                group=cfg.wandb_group or None,
                tags=cfg.wandb_tags,
                sync_tensorboard=True,
                id=wandb_unique_id,
                name=experiment_name,
                resume=True,
                settings=wandb.Settings(start_method='thread'),
            )
       
            if cfg.wandb_logcode_dir:
                wandb.run.log_code(root=cfg.wandb_logcode_dir)
                print('wandb running directory........', wandb.run.dir)

        print('Initializing WandB...')
        try:
            init_wandb()
        except Exception as exc:
            print(f'Could not initialize WandB! {exc}')

        if isinstance(self.cfg, dict):
            wandb.config.update(self.cfg, allow_val_change=True)
        else:
            wandb.config.update(omegaconf_to_dict(self.cfg), allow_val_change=True)