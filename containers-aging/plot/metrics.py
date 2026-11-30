"""
Contas sobre os CSVs brutos do coletor (src/monitoring.py). Cada funcao le' um arquivo de uma
pasta de resultados e devolve DataFrame(s) indexados pelo date_time, ja' nas unidades dos graficos
(ou None se o arquivo nao existe). Contadores acumulados viram a media do intervalo entre duas
amostras, usando a coluna uptime_s como relogio; a primeira amostra so' serve de referencia.

Nova metrica: uma funcao aqui e uma entrada em PLOTS (plot_data.py).
"""
import re
from pathlib import Path
from typing import Optional

import pandas as pd

from phases import read_phases

MB = 1024  # os arquivos brutos estao em kB


def read(folder, filename: str) -> Optional[pd.DataFrame]:
    path = Path(folder) / filename
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_csv(path, sep=";", parse_dates=["date_time"])


def environment(folder) -> dict:
    """environment.txt (chave=valor) gravado pelo coletor."""
    path = Path(folder) / "environment.txt"
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def _by_time(frame: pd.DataFrame, date_time: pd.Series) -> pd.DataFrame:
    frame.index = pd.DatetimeIndex(date_time, name="date_time")
    return frame


def _per_second(df: pd.DataFrame) -> tuple:
    """(diferencas entre amostras consecutivas, segundos entre elas), sem a primeira amostra."""
    delta = df.drop(columns="date_time").diff().iloc[1:]
    return delta, delta.pop("uptime_s")


def cpu(folder) -> Optional[pd.DataFrame]:
    """% de CPU da maquina em cada intervalo, como o mpstat (usr e nice sem o tempo de guest)."""
    df = read(folder, "cpu.csv")
    if df is None:
        return None
    d, _ = _per_second(df)
    total = d[["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"]].sum(axis=1)
    pct = lambda ticks: (ticks.clip(lower=0) / total * 100).where(total > 0, 0.0)
    out = pd.DataFrame({
        "usr": pct(d["user"] - d["guest"]), "nice": pct(d["nice"] - d["guest_nice"]), "sys": pct(d["system"]),
        "iowait": pct(d["iowait"]), "soft": pct(d["softirq"]), "irq": pct(d["irq"]), "steal": pct(d["steal"]),
        "idle": pct(d["idle"]),
    })
    return _by_time(out, df["date_time"].iloc[1:])


def memory(folder) -> Optional[pd.DataFrame]:
    """MB. used = MemTotal - MemAvailable (a definicao do "free" do procps 4, igual em todas as distros)."""
    df = read(folder, "memory.csv")
    if df is None:
        return None
    out = pd.DataFrame({
        "used": df["MemTotal"] - df["MemAvailable"], "cached": df["Cached"], "buffers": df["Buffers"],
        "swap_used": df["SwapTotal"] - df["SwapFree"],
    }) / MB
    return _by_time(out, df["date_time"])


def disk(folder) -> Optional[pd.DataFrame]:
    """GB usados em "/", como a coluna Used do df."""
    df = read(folder, "disk.csv")
    if df is None:
        return None
    used = (df["blocks"] - df["blocks_free"]) * df["block_size"] / 1024 ** 3
    return _by_time(pd.DataFrame({"used": used}), df["date_time"])


def disk_io(folder) -> Optional[pd.DataFrame]:
    """Taxas por segundo do disco (como o iostat -d); setores de 512 bytes."""
    df = read(folder, "disk_io.csv")
    if df is None:
        return None
    d, seconds = _per_second(df)
    out = pd.DataFrame({
        "tps": (d["rd_ios"] + d["wr_ios"] + d["dc_ios"]) / seconds, "kB_read_s": d["rd_sectors"] / 2 / seconds,
        "kB_wrtn_s": d["wr_sectors"] / 2 / seconds, "kB_dscd_s": d["dc_sectors"] / 2 / seconds,
    })
    return _by_time(out, df["date_time"].iloc[1:])


def zombies(folder) -> Optional[pd.DataFrame]:
    df = read(folder, "zombies.csv")
    return None if df is None else _by_time(df[["zombies"]].copy(), df["date_time"])


def processes(folder) -> dict:
    """
    {processo: DataFrame} com a soma de todas as instancias em cada amostra. cpu e' % de um nucleo
    (como o pidstat) no intervalo desde a amostra anterior: para cada instancia, o que ela gastou
    no intervalo (ou desde que nasceu, se nasceu dentro dele). Instancias que morreram no meio
    do intervalo nao entram (a CPU delas ja' nao pode ser lida).
    """
    df = read(folder, "processes.csv")
    if df is None:
        return {}
    clk_tck = int(environment(folder).get("CLK_TCK", 100))
    mem = read(folder, "memory.csv")
    mem_total_kb = mem["MemTotal"].iloc[0] if mem is not None else float("nan")
    df["ticks"] = df["utime_ticks"] + df["stime_ticks"]

    result = {}
    for name, rows in df.groupby("process", sort=False):
        records, previous, previous_uptime = [], {}, None
        for uptime, sample in rows.groupby("uptime_s", sort=True):
            current = {(pid, start): ticks for pid, start, ticks in
                       zip(sample["pid"], sample["start_ticks"], sample["ticks"])}
            cpu_pct = None
            if previous_uptime is not None:
                used = sum(ticks - previous[key] if key in previous else ticks if key[1] / clk_tck >= previous_uptime
                           else 0 for key, ticks in current.items())
                cpu_pct = used / clk_tck / (uptime - previous_uptime) * 100
            previous, previous_uptime = current, uptime
            records.append({
                "date_time": sample["date_time"].iloc[0], "cpu": cpu_pct,
                "mem": sample["rss_kb"].sum() / mem_total_kb * 100, "rss": sample["rss_kb"].sum() / MB,
                "vsz": sample["vsz_kb"].sum() / MB, "swap": sample["swap_kb"].sum() / MB,
                "threads": sample["threads"].sum(), "processes": len(sample),
            })
        out = pd.DataFrame(records).dropna(subset=["cpu"])
        if not out.empty:
            result[name] = out.set_index("date_time")
    return result


def lifecycle(folder) -> dict:
    """{container: DataFrame} com o tempo (s) de cada etapa do ciclo de vida."""
    df = read(folder, "lifecycle.csv")
    if df is None:
        return {}
    result = {}
    for name, rows in df.groupby("container", sort=False):
        steps = rows.drop(columns=["container", "date_time"]) / 1e9
        steps.columns = [column.removesuffix("_ns") for column in steps.columns]
        result[name] = _by_time(steps, rows["date_time"])
    return result


def energy_rapl(folder) -> Optional[pd.DataFrame]:
    """
    Joules de cada dominio RAPL ("package" soma package-0, package-1...) em cada intervalo, corrigindo
    a volta do contador; total_j = package + dram; cpu_temp_c da temperatura do pacote.
    """
    df = read(folder, "energy_rapl.csv")
    if df is None:
        return None
    df = df.sort_values(["zone", "uptime_s"])
    delta = df.groupby("zone")["energy_uj"].diff()
    df["joules"] = delta.where(delta >= 0, delta + df["max_energy_range_uj"]) / 1e6
    df["domain"] = df["zone"].map(lambda zone: re.sub(r"-\d+$", "", zone))
    out = df.dropna(subset=["joules"]).pivot_table(index="date_time", columns="domain", values="joules", aggfunc="sum")
    out.columns = [f"{domain}_j" for domain in out.columns]
    if {"package_j", "dram_j"} & set(out.columns):
        out["total_j"] = out.get("package_j", 0) + out.get("dram_j", 0)
    temp = read(folder, "cpu_temp.csv")
    if temp is not None:
        out = out.join(temp.groupby("date_time")["millicelsius"].mean().rename("cpu_temp_c") / 1000)
    return out


def energy_smart_plug(folder) -> Optional[pd.DataFrame]:
    """Potencia (W), energia em cada intervalo e acumulada (kWh) e estado da tomada."""
    df = read(folder, "energy_smart_plug.csv")
    if df is None:
        return None
    power_w = df["power_mw"] / 1000
    kwh = power_w * df["uptime_s"].diff().fillna(0) / 3_600_000
    out = pd.DataFrame({"power_w": power_w, "kwh_interval": kwh, "kwh_total": kwh.cumsum(), "state": df["state"]})
    return _by_time(out, df["date_time"])


def response_time(folder) -> Optional[pd.DataFrame]:
    """<cenario>/<cenario>.csv de start_server_response.sh (fora do coletor)."""
    df = read(folder, f"{Path(folder).name}.csv")
    if df is None:
        return None
    values = df.drop(columns="date_time").replace(",", ".", regex=True).apply(pd.to_numeric, errors="coerce")
    return _by_time(values, df["date_time"])


# ---- coletor, eventos e resumos por fase ----------------------------------------------------------
def monitoring_cost(folder) -> dict:
    """
    {parte do coletor: DataFrame} com a CPU (% de um nucleo) de cada intervalo: das threads da parte,
    dos comandos que ela executa e o total; e quantos comandos ela executou no intervalo.
    """
    df = read(folder, "monitoring_cost.csv")
    if df is None:
        return {}
    result = {}
    for part, rows in df.groupby("part", sort=False):
        rows = rows.sort_values("uptime_s")
        d = rows[["uptime_s", "threads_cpu_s", "commands_cpu_s", "commands"]].diff().iloc[1:]
        seconds = d["uptime_s"].where(d["uptime_s"] > 0)
        out = pd.DataFrame({
            "cpu": (d["threads_cpu_s"] + d["commands_cpu_s"]).clip(lower=0) / seconds * 100,
            "threads_cpu": d["threads_cpu_s"].clip(lower=0) / seconds * 100,
            "commands_cpu": d["commands_cpu_s"].clip(lower=0) / seconds * 100,
            "commands": d["commands"].clip(lower=0),
        })
        if not out.dropna().empty:
            result[part] = _by_time(out, rows["date_time"].iloc[1:])
    return result


def collector(folder) -> Optional[pd.DataFrame]:
    """Processo coletor inteiro: CPU (% de um nucleo) no intervalo, RSS e VSZ (MB) e threads."""
    df = read(folder, "collector.csv")
    if df is None or len(df) < 2:
        return None
    d = df[["uptime_s", "self_cpu_s", "commands_cpu_s"]].diff().iloc[1:]
    seconds = d["uptime_s"].where(d["uptime_s"] > 0)
    out = pd.DataFrame({
        "cpu": (d["self_cpu_s"] + d["commands_cpu_s"]).clip(lower=0) / seconds * 100,
        "self_cpu": d["self_cpu_s"].clip(lower=0) / seconds * 100,
        "commands_cpu": d["commands_cpu_s"].clip(lower=0) / seconds * 100,
        "rss": df["rss_kb"].iloc[1:] / MB, "vsz": df["vsz_kb"].iloc[1:] / MB, "threads": df["threads"].iloc[1:],
    })
    if "swap_kb" in df:  # arquivos antigos nao tem o swap do coletor
        out["swap"] = df["swap_kb"].iloc[1:] / MB
    return _by_time(out, df["date_time"].iloc[1:])


def monitoring_overhead(folder) -> Optional[pd.DataFrame]:
    """
    Custo do monitoramento em cada intervalo (Figura 16 / Tabela VI do artigo): CPU (% de um nucleo)
    so' das partes de monitoramento (systemtap, ciclo de vida, maquina, custo, energia), uma coluna
    por parte e o total "cpu"; e a memoria do processo coletor: mem (% da RAM), rss e swap (MB).
    O stressload (carga) e a thread principal (controle) ficam de fora da CPU.
    """
    cost = read(folder, "monitoring_cost.csv")
    process = collector(folder)
    if cost is None or process is None:
        return None
    parts = {part: df["cpu"] for part, df in monitoring_cost(folder).items()
             if (cost.loc[cost["part"] == part, "role"] == "monitoring").any()}
    if not parts:
        return None
    out = pd.DataFrame(parts).fillna(0)
    out.columns = [f"cpu_{part}" for part in out.columns]
    out["cpu"] = out.sum(axis=1)
    mem = read(folder, "memory.csv")
    mem_total_mb = mem["MemTotal"].iloc[0] / MB if mem is not None else float("nan")
    memory = pd.DataFrame({"mem": process["rss"] / mem_total_mb * 100, "rss": process["rss"]})
    if "swap" in process:
        memory["swap"] = process["swap"]
    return out.join(memory, how="inner")


def _sample_clock(folder) -> Optional[pd.Series]:
    """Horarios das amostras da maquina (cpu.csv): o eixo das series de eventos acumulados."""
    df = read(folder, "cpu.csv")
    return None if df is None else df["date_time"]


def _cumulative(events: pd.DataFrame, key: str, clock: pd.Series) -> pd.DataFrame:
    """Quantos eventos de cada `key` aconteceram ate' cada horario de `clock` (uma coluna por valor)."""
    out = {}
    for value, rows in events.groupby(key):
        times = rows["date_time"].sort_values().to_numpy()
        out[str(value)] = times.searchsorted(clock.to_numpy(), side="right")
    return _by_time(pd.DataFrame(out, index=range(len(clock))), clock)


def kernel_events(folder) -> Optional[pd.DataFrame]:
    """Mensagens do kernel (killed, oom) acumuladas ate' cada amostra. Vazio = nenhum evento."""
    path, clock = Path(folder) / "kernel.csv", _sample_clock(folder)
    if not path.exists() or clock is None:
        return None
    rows = []
    for line in path.read_text().splitlines()[1:]:  # o texto do kernel pode conter ";"
        kind, _, rest = line.partition(";")
        date_time = rest.rsplit(";", 1)[-1]
        rows.append({"kind": kind, "date_time": pd.to_datetime(date_time, errors="coerce")})
    events = pd.DataFrame(rows, columns=["kind", "date_time"]).dropna()
    return None if events.empty else _cumulative(events, "kind", clock)


def errors(folder) -> Optional[pd.DataFrame]:
    """Falhas de containers (start, kill, force-remove, lifecycle...) acumuladas ate' cada amostra."""
    df, clock = read(folder, "errors.csv"), _sample_clock(folder)
    if df is None or clock is None:
        return None
    return _cumulative(df.assign(key=df["event"] + " " + df["container"].astype(str)), "key", clock)


def containers_per_stress(folder) -> Optional[pd.DataFrame]:
    """Containers criados e removidos por imagem em cada periodo de stress (linhas = periodos)."""
    path = Path(folder) / "qtd_containers.csv"
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, sep=";", parse_dates=["date"])
    # cada linha e' gravada quando a thread termina: pertence ao ultimo stress iniciado antes dela
    starts = sorted(phase["start"] for phase in read_phases(folder) if phase["name"] == "stress")
    if starts:
        df["period"] = pd.Series(starts).searchsorted(df["date"], side="right")
    else:
        df["period"] = 1
    return df.pivot_table(index="period", columns="thread", values="qtd_containers", aggfunc="sum")


def rejuvenation(folder) -> Optional[pd.DataFrame]:
    """Duracao (s) e o que foi removido em cada aplicacao do rejuvenescimento."""
    df = read(folder, "rejuvenation.csv")
    if df is None:
        return None
    details = df["details"].fillna("").map(
        lambda text: dict(item.split("=", 1) for item in str(text).split(",") if "=" in item))
    out = pd.concat([df[["method", "duration_s"]], pd.DataFrame(list(details)).apply(pd.to_numeric, errors="coerce")],
                    axis=1)
    out.index = pd.RangeIndex(1, len(out) + 1, name="application")
    return out
