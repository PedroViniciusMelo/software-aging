"""
Leitura do config.yaml em objetos tipados. O config.yaml e' a fonte unica dos valores: toda chave
dele e' obrigatoria aqui (sem padrao duplicado). So' tem padrao o que e' opcional de verdade (fica
comentado no config.yaml ou e' detectado automaticamente).
"""
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)  # pasta que contem main.py (src/..)
DEFAULT_CONFIG_PATH = f"{PROJECT_ROOT}/config.yaml"


@dataclass
class GeneralConfig:
    runs: int
    plot_results: bool


@dataclass
class SetupConfig:
    rebuild_images: bool
    teastore_start_interval: int


@dataclass
class ProcessesConfig:
    """
    Processos do host monitorados, pelo nome exato (/proc/<pid>/comm, como "pgrep -x"): a lista
    do runtime em uso seguida da comum, na ordem, sem repetir.
    """
    common: list
    docker: list
    podman: list

    def for_runtime(self, runtime: str) -> list:
        return list(dict.fromkeys((getattr(self, runtime, None) or []) + (self.common or [])))


@dataclass
class MonitoringConfig:
    sleep_time: int
    sleep_time_container_metrics: int
    stap_max_attempts: int
    stap_retry_delay: int
    stap_overload_threshold: int
    stap_overload_interval: int
    stop_grace: int
    lifecycle_stop_timeout: int
    processes: ProcessesConfig
    disk_device: Optional[str] = None


@dataclass
class LifecycleConfig:
    start_max_retries: int
    start_retry_delay: int
    stop_timeout: Optional[int] = None


@dataclass
class EnergyConfig:
    enable_rapl: bool
    sleep_time_rapl: int
    rapl_zones: list
    enable_smart_plug: bool
    sleep_time_smart_plug: int
    smart_plug_ip: str
    smart_plug_username: str
    smart_plug_password: str


@dataclass
class RejuvenationConfig:
    enabled: bool
    method: str
    delay: int
    protected_images: list


@dataclass
class LoggingConfig:
    informative: bool
    to_file: bool
    console: bool


@dataclass
class StressloadConfig:
    stressload_first: bool
    max_stress_time: int
    wait_after_stress: int
    min_lifecycle_runs: int
    max_lifecycle_runs: int
    min_qtt_containers: int
    max_qtt_containers: int
    port_offset: int


@dataclass
class ContainerConfig:
    name: str
    version: str
    host_port: int
    port: int
    min_container_wait_time: int
    max_container_wait_time: int
    env: dict = field(default_factory=dict)


@dataclass
class Config:
    general: GeneralConfig
    setup: SetupConfig
    monitoring: MonitoringConfig
    stressload: StressloadConfig
    containers: list
    energy: EnergyConfig
    rejuvenation: RejuvenationConfig
    logging: LoggingConfig
    lifecycle: LifecycleConfig

    @property
    def logs_path(self) -> str:
        return f"{PROJECT_ROOT}/logs"


def _build(cls, data: Optional[dict], section: str):
    data = dict(data or {})
    names = {item.name for item in fields(cls)}
    missing = [item.name for item in fields(cls) if item.name not in data
               and item.default is MISSING and item.default_factory is MISSING]
    if missing:
        raise SystemExit(f"config.yaml: missing keys in '{section}': {', '.join(missing)}")
    unknown = sorted(key for key in data if key not in names)
    if unknown:
        print(f"Aviso: chaves desconhecidas ignoradas em '{section}': {', '.join(unknown)}")
    return cls(**{key: value for key, value in data.items() if key in names})


def load_config(path: str = DEFAULT_CONFIG_PATH) -> Config:
    with open(path, "r") as yml_file:
        data = yaml.safe_load(yml_file)

    monitoring = dict(data.get("monitoring") or {})
    processes = _build(ProcessesConfig, monitoring.pop("processes", None), "monitoring.processes")
    return Config(
        general=_build(GeneralConfig, data.get("general"), "general"),
        setup=_build(SetupConfig, data.get("setup"), "setup"),
        monitoring=_build(MonitoringConfig, {**monitoring, "processes": processes}, "monitoring"),
        stressload=_build(StressloadConfig, data.get("stressload"), "stressload"),
        containers=[_build(ContainerConfig, container, f"containers[{index}]")
                    for index, container in enumerate(data.get("containers") or [])],
        energy=_build(EnergyConfig, data.get("energy"), "energy"),
        rejuvenation=_build(RejuvenationConfig, data.get("rejuvenation"), "rejuvenation"),
        logging=_build(LoggingConfig, data.get("logging"), "logging"),
        lifecycle=_build(LifecycleConfig, data.get("lifecycle"), "lifecycle"),
    )
