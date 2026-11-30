# containers-aging

Benchmark de **envelhecimento de software em plataformas de containers** (Docker e Podman).
É a implementação do benchmark proposto em
[*Benchmarking Software Aging Effects in Container Platforms*](https://doi.org/10.1109/TR.2025.3612809)
(IEEE Transactions on Reliability, 2025).

O benchmark mantém uma aplicação de microsserviços rodando (o **workload**, TeaStore), aplica
ciclos periódicos de criação e destruição de containers (o **stressload**) e mede continuamente a
máquina, os processos do runtime e a fragmentação de memória do kernel. Depois, testes de
tendência (Mann-Kendall e Theil-Sen) mostram se há vazamento de memória, degradação de CPU ou
fragmentação crescente ao longo do tempo.

- [Como citar](#como-citar)
- [O benchmark](#o-benchmark)
- [Requisitos e topologia](#requisitos-e-topologia)
- [Passo a passo](#passo-a-passo)
- [Configuração](#configuração)
- [O que é gerado](#o-que-é-gerado)
- [Análise dos resultados](#análise-dos-resultados)
- [Rejuvenescimento](#rejuvenescimento)
- [Organização do código](#organização-do-código)
- [Como estender](#como-estender)
- [Diferenças em relação à versão usada no artigo](#diferenças-em-relação-à-versão-usada-no-artigo)

## Como citar

Se usar este benchmark ou os resultados dele, cite:

```bibtex
@ARTICLE{11192627,
  author={Melo, Pedro and Ferreira, João and Araujo, Jean and Vieira, Marco},
  journal={IEEE Transactions on Reliability},
  title={Benchmarking Software Aging Effects in Container Platforms},
  year={2025},
  volume={74},
  number={4},
  pages={5015-5029},
  keywords={Aging;Benchmark testing;Software reliability;Containers;Degradation;Measurement;Market research;Stress measurement;Memory management;Cloud computing;Benchmarking;containerization platforms;software aging},
  doi={10.1109/TR.2025.3612809}}
```

## O benchmark

### Componentes

| Componente | O que é | Onde está |
|---|---|---|
| **Workload** | [TeaStore](https://github.com/DescartesResearch/TeaStore): loja online com 7 microsserviços (registry, db, persistence, auth, recommender, image, webui), sob carga de **50 usuários simultâneos** do JMeter navegando por todas as páginas | `start_teastore.sh`, `teastore_browse_nogui.jmx`, `start_server_response.sh` |
| **Stressload** | ciclos de criar → parar → remover containers de **Postgres, Redis, RabbitMQ e Nginx**, com quantidades e esperas aleatórias | `src/stressload.py` |
| **Monitoramento** | CPU, memória, swap, disco, I/O, processos do runtime, zumbis, mensagens do kernel, tempos do ciclo de vida de um container e fragmentação de memória (systemtap) | `src/monitoring.py`, `fragmentation.stp` |
| **Análise** | gráficos com as fases do experimento, Mann-Kendall, Theil-Sen e índice de envelhecimento | `plot/` |

Imagens do stressload (Tabela I do artigo), definidas em `containers` no `config.yaml`:

| Container | Versão |
|---|---|
| Postgres | 16.4-bookworm |
| Redis | 7.4.0-bookworm |
| RabbitMQ | 4.0-rc-management |
| Nginx | 1.27.1-bookworm |

### Procedimento

O experimento tem **4 iterações** (14 dias). Cada uma tem **12 h só de workload** (descanso),
seguidas de **3 dias de workload + stressload**. Os descansos mostram se os recursos são
liberados ou continuam acumulando.

```mermaid
flowchart TD
    A[Limpa logs, containers e imagens] --> B[Prepara as imagens do stressload]
    B --> C[Sobe o TeaStore]
    C --> D[Inicia o monitoramento]
    D --> E{iteração < runs?}
    E -- sim --> F[Descanso: só workload<br/>wait_after_stress = 12 h]
    F --> G[Stressload<br/>max_stress_time = 3 dias]
    G --> H[Rejuvenescimento<br/>opcional]
    H --> E
    E -- não --> I[Descanso final, para o monitoramento,<br/>salva em results/ e gera os gráficos]
```

O stressload segue a estrutura de threads da Seção III-E do artigo:

1. **Processo principal** (`src/environment.py`): sobe o TeaStore e o monitoramento e repete as
   iterações. O JMeter roda em outra máquina (ver [topologia](#requisitos-e-topologia)).
2. **Thread por imagem** (`StressLoad.container_thread`): uma por container de
   `containers`. Carrega a imagem `temp_<nome>` e, até acabar o período de stress, repete:
   sorteia **3 a 5 lotes** (`min/max_lifecycle_runs`), roda os lotes em paralelo e espera
   todos terminarem.
3. **Thread de lote** (`StressLoad.container_stressload`): espera **1 a 10 s**
   (`min/max_container_wait_time` do container), sorteia **5 a 10 containers**
   (`min/max_qtt_containers`) e, um de cada vez, **cria, para e remove** cada um:

   ```
   <runtime> run --name temp_<nome>-<lote>-<i> -td -p <host_port+100+lote>:<port> [-e ...] --init temp_<nome>
   <runtime> stop temp_<nome>-<lote>-<i>
   <runtime> rm -v temp_<nome>-<lote>-<i>
   ```

   Cada lote usa a porta `host_port + port_offset (100) + índice do lote`, para não haver conflito
   entre lotes paralelos. O `-v` remove os volumes anônimos. Falhas têm novas tentativas e
   fallbacks (`kill` e `rm -f`), registrados em `logs/errors.csv`.

Em paralelo, o **monitor de ciclo de vida** carrega a imagem `<nome>` (sem o prefixo `temp_`) a
cada `sleep_time_container_metrics` segundos. Ele mede em nanossegundos o tempo de cada etapa
(load, run, stop, rm, rmi) na porta `host_port` original.

### Métricas

- **Vazamento de memória:** memória usada (`MemTotal − MemAvailable`) e swap usado.
- **Degradação de CPU:** `%usr` e `%sys` da máquina em cada intervalo.
- **Fragmentação de memória:** o tracepoint do kernel `mm_page_alloc_extfrag`, por processo
  (`fragmentation.stp`, impresso a cada 240 s).
- **Outras:** disco, I/O, processos do runtime (CPU, RSS, VSZ, threads, swap, instâncias), zumbis,
  OOM/killed do kernel, tempo de resposta do TeaStore e custo do próprio monitoramento.

As tendências são avaliadas com o teste de **Mann-Kendall** (existência de tendência) e com o
estimador de **Theil-Sen** (inclinação, por exemplo MB/dia). O **índice de envelhecimento**
combina as inclinações normalizadas entre os cenários.

## Requisitos e topologia

```
            ┌───────────────────────┐
            │ Controller (JMeter)   │  50 usuários por VM + tempo de resposta
            └──────────┬────────────┘
                 LAN   │
   ┌───────────────────┼────────────────────┐
   │ Host (KVM/libvirt)│                    │
   │  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
   │  │ VM cenário 1 │ │ VM cenário 2 │ │ VM cenário 3 │  um cenário (SO + runtime) por VM
   │  │ TeaStore     │ │ ...          │ │ ...          │  coletor e stressload dentro da VM
   │  │ stressload   │ │              │ │              │
   │  │ coletor      │ │              │ │              │
   │  └──────────────┘ └──────────────┘ └──────────────┘
   └────────────────────────────────────────┘
```

- **Um cenário por VM**, com uma VM dedicada só ao experimento. O coletor **apaga todos os
  containers, imagens e volumes** do runtime ao iniciar.
- No artigo, cada VM tinha 5 vCPUs, 16 GB de RAM, 8 GB de swap, 70 GiB de disco, I/O limitado a
  150 MB/s e rede a 100 Mbps, com instalação mínima. Os limites iguais em todas as VMs evitam
  que uma VM interfira nas outras.
- O JMeter roda numa máquina separada, para o consumo dele não entrar nas medições.
- **Sistemas:** Debian, Ubuntu e Fedora. **Runtimes:** Docker ou Podman, **nunca os dois na
  mesma VM**, porque o coletor detecta o runtime e exige exatamente um.
- **root**: necessário para o systemtap, o `dmesg` e o runtime rootful.

## Passo a passo

### 1. Instalar (em cada VM, como root)

```bash
git clone https://github.com/PedroViniciusMelo/software-aging && cd software-aging/containers-aging
sudo install/install.sh --runtime docker --docker-version 27.2.0 --monitoring yes
# ou: sudo install/install.sh --runtime podman --podman-version 5.1.2 --monitoring yes
```

O instalador:
- compila do fonte, em versões fixas e conferidas, o runtime (com containerd/runc ou
  crun/conmon/netavark) e o systemtap;
- instala sysstat, os headers e os símbolos de debug do kernel;
- cria o ambiente Python em `env/`.

Versões disponíveis, motivos e detalhes estão em [`install/README.md`](install/README.md). Sem
argumentos, ele abre um menu interativo.

### 2. Configurar o experimento

Edite o `config.yaml`. Para reproduzir o artigo, use os valores da coluna "Artigo" da
[tabela de configuração](#configuração). O arquivo versionado está com valores de validação,
para um teste rápido de ~15 min.

### 3. Validar (recomendado)

Antes dos 14 dias, rode um ciclo curto com os valores de validação. Confira em `results/` se
os gráficos, o `lifecycle.csv` e o `fragmentation_*.csv` têm dados e se o `errors.csv` está vazio
ou quase.

### 4. Rodar (como root)

```bash
env/bin/python main.py              # usa o config.yaml do projeto
env/bin/python main.py outro.yaml   # outro arquivo de configuração
```

Para um experimento de dias, rode dentro de `tmux`/`screen` (ou como serviço), para ele não
morrer quando a sessão SSH cair.

O coletor faz, nesta ordem:
1. limpa `logs/` e o runtime;
2. baixa as imagens (`setup.rebuild_images`) e as salva como `<nome>.tar` e `temp_<nome>.tar`
   na pasta do projeto;
3. sobe o TeaStore, com `setup.teastore_start_interval` segundos entre os serviços;
4. inicia o monitoramento e executa as iterações.

Ao terminar, ele copia `logs/` para `results/<cenário>_<data>` (por exemplo
`results/debian12_docker_27.2.0_20261125-1830`) e gera os gráficos em `plots_img/`. Para
desligar essa etapa, use `general.plot_results: false`.

Enquanto roda, o terminal aceita comandos (`logging.console`):

| Comando | Mostra |
|---|---|
| `status` | fase, run e horário previsto de término |
| `threads` | threads de cada parte (monitores, stressload, principal), com TID, CPU e o que cada uma está fazendo |
| `children` | comandos externos em execução (docker/podman, stap, dmesg...) |
| `cost` | custo do monitoramento |
| `log info` / `log quiet` | nível de log |

Os logs também vão para `logs/collector.log`.

**Para parar antes do fim**, use Ctrl+C ou SIGTERM. O coletor encerra os comandos em execução e
sai sem salvar em `results/`. O que já foi coletado fica em `logs/` até o próximo experimento.

### 5. Iniciar o workload (no controller)

Com o TeaStore no ar (`http://<ip-da-vm>:8080/tools.descartes.teastore.webui/`), inicie no
controller:
- o JMeter com `teastore_browse_nogui.jmx` (50 usuários, rampa de 60 s);
- o medidor de tempo de resposta.

O `start_server_response.sh` faz isso para várias VMs ao mesmo tempo. Ajuste nele o caminho do
JMeter, os IPs das VMs e os nomes dos arquivos, que devem seguir o
[formato de cenário](#nomes-dos-cenários):

```bash
./start_server_response.sh
```

Ao fim, copie `<cenário>.csv` (tempo de resposta) e `jmeter_<cenário>.csv` para a pasta do
cenário em `results/`.

### 6. Analisar

Junte as pastas de `results/` de todas as VMs numa só e rode as análises
([detalhes](#análise-dos-resultados)).

## Configuração

Valores usados no artigo (Seção III-E e Tabela IV) e os valores atuais do `config.yaml`:

| Parâmetro | Artigo | `config.yaml` atual | Significado |
|---|---|---|---|
| `general.runs` | 4 | 2 | iterações (descanso + stress) |
| `stressload.wait_after_stress` | 43200 (12 h) | 150 | descanso, só workload (s) |
| `stressload.max_stress_time` | 259200 (3 dias) | 300 | stress (s) |
| `stressload.stressload_first` | false | false | `true` inverte a ordem (stress antes do descanso) |
| `stressload.min/max_lifecycle_runs` | 3 / 5 | 3 / 5 | lotes paralelos por imagem em cada ciclo |
| `stressload.min/max_qtt_containers` | 5 / 10 | 5 / 10 | containers por lote |
| `containers[].min/max_container_wait_time` | 1 / 10 | 1 / 10 | espera antes de cada lote (s) |
| `stressload.port_offset` | 100 | 100 | deslocamento das portas do stressload |
| `setup.teastore_start_interval` | 60 | 15 | intervalo entre os serviços do TeaStore (s) |
| `setup.rebuild_images` | true | false | baixa e salva as imagens antes de começar |
| `monitoring.sleep_time` | 60 | 15 | intervalo das métricas da máquina e dos processos (s) |
| `monitoring.sleep_time_container_metrics` | 240 | 60 | intervalo do monitor de ciclo de vida (s) |
| `monitoring.stap_retry_delay` | 120 | 30 | espera para reiniciar o systemtap (s) |
| `rejuvenation.enabled` | false (estudo principal) | true | ver [Rejuvenescimento](#rejuvenescimento) |

A duração total é `runs × (wait_after_stress + max_stress_time)`, mais um descanso final de
`wait_after_stress`.

Outras seções:
- `lifecycle`: tentativas e espera para subir containers e o timeout do `stop`;
- `monitoring.processes`: nomes exatos dos processos monitorados, por runtime e comuns;
- `monitoring.disk_device`: disco do I/O, detectado sozinho se omitido;
- `energy`: RAPL e smart plug, opcionais e desligados;
- `logging`.

Os comentários no `config.yaml` explicam cada campo.

## O que é gerado

`logs/` (copiado para `results/<cenário>_<data>/`) contém só **valores brutos**:
- contadores acumulados do kernel, kB, ns;
- uma linha por instância de processo;
- um CSV por métrica, todos com `date_time`.

As contas ficam em `plot/metrics.py`: CPU em %, taxas de disco, soma das instâncias, MB/GB,
energia por intervalo. Contadores acumulados vêm com `uptime_s`, que serve de relógio para as
taxas.

| Arquivo | Conteúdo |
|---|---|
| `cpu.csv` | linha `cpu` do `/proc/stat` (ticks acumulados: user, nice, system, idle, iowait, ...) |
| `memory.csv` | campos do `/proc/meminfo` (kB) |
| `disk.csv` | `statvfs("/")`: tamanho do bloco, blocos totais, livres e disponíveis |
| `disk_io.csv` | os 17 campos do `/proc/diskstats` do disco monitorado |
| `processes.csv` | uma linha por instância de cada processo monitorado: pid, início, utime/stime em ticks, threads, VSZ, RSS e swap (kB) |
| `zombies.csv` | quantidade de processos zumbis |
| `kernel.csv` | mensagens novas do kernel sobre processos mortos (`killed`) e OOM (`oom`) |
| `lifecycle.csv` | tempo (ns) de cada etapa do ciclo de vida de cada container (carregar imagem, subir, parar, remover container e imagem) |
| `fragmentation_*.csv` | fragmentação de memória por processo (systemtap); um arquivo por (re)início do stap |
| `qtd_containers.csv` | containers criados e removidos por cada thread de stressload em cada período |
| `errors.csv` | falhas ao subir, matar ou remover containers |
| `runs.csv` | início de cada fase (`sleep`, `stress`, `rejuvenation`), usado para marcar as fases nos gráficos |
| `rejuvenation.csv` | cada aplicação do rejuvenescimento (método, duração e o que foi removido) |
| `monitoring_cost.csv`, `collector.csv` | custo do monitoramento: CPU acumulada de cada parte e do processo coletor (RSS, VSZ, swap, threads) |
| `energy_rapl.csv`, `cpu_temp.csv`, `energy_smart_plug.csv` | energia, quando habilitada |
| `collector.log`, `config.yaml` | log do coletor e cópia do config usado |
| `environment.txt`, `build-manifest.txt` | sistema, kernel, `CLK_TCK`, disco, processos e versões exatas do que foi compilado |

### Nomes dos cenários

Os scripts de `plot/` identificam o cenário pelo nome da pasta, no formato
`<sistema><versão>_<runtime>_<versão>`, por exemplo `debian12_docker_27.2.0` ou
`ubuntu24_podman_5.1.2`. O coletor já usa esse formato em `results/`. Os arquivos do JMeter
precisam seguir o mesmo nome.

## Análise dos resultados

Com todas as pastas de cenário dentro de `results/`:

```bash
env/bin/python plot/plot_data.py results/                    # gráficos de cada cenário (<cenário>/plots_img)
env/bin/python plot/mannkendall.py results/                  # Mann-Kendall por cenário e por fase -> results/mann_kendall_results.csv
env/bin/python plot/mannkendall_summary.py results/          # resumo e gráfico de barras dos z
env/bin/python plot/theilsen.py results/                     # Theil-Sen e índice de envelhecimento (CSV/PNG no diretório atual)
```

- **`plot_data.py`:** gera um gráfico por CSV coletado. Os descansos aparecem em verde e os
  rejuvenescimentos em laranja; as faixas vêm do `runs.csv`, com os horários reais de cada fase.

  | Gráfico | Origem |
  |---|---|
  | CPU, Memory, Disk, Read and Write, Zumbis | `cpu.csv`, `memory.csv`, `disk.csv`, `disk_io.csv`, `zombies.csv` |
  | Process - \<nome> | `processes.csv` (soma das instâncias de cada processo) |
  | Container Metrics - \<container> | `lifecycle.csv` (segundos por etapa) |
  | Fragmentation | `fragmentation_*.csv` (top processos) |
  | **Monitoring overhead** | resumo do custo do monitoramento numa figura, como a Figura 16 e a Tabela VI do artigo: CPU só das partes de monitoramento (total e por parte), %mem, RSS e swap do coletor, e uma tabela com média ± desvio e Mann-Kendall (também em `monitoring_overhead.csv`) |
  | Monitoring cost - \<parte>, Collector | `monitoring_cost.csv`, `collector.csv` (detalhe de cada parte e do processo coletor) |
  | Kernel events, Container errors | `kernel.csv`, `errors.csv` (eventos acumulados até cada amostra) |
  | Stressload - containers per stress period | `qtd_containers.csv` (barras por período de stress) |
  | Rejuvenation | `rejuvenation.csv` (duração e o que foi removido em cada aplicação) |
  | Energy, JMeter, Server response time | quando existem os arquivos |

  Os gráficos de série temporal trazem regressão linear e Mann-Kendall. Os de barras são resumos
  por período e não trazem.
- **`mannkendall.py`:** roda o teste na série completa ("Full") e em cada fase
  ("Run 1 - rest", "Run 1 - stress", ...).
- **`theilsen.py`:** calcula as inclinações por dia de memória usada, swap, `%usr` e `%sys`,
  normaliza entre os cenários e combina tudo no índice de envelhecimento (Tabela V do artigo).

## Rejuvenescimento

Com `rejuvenation.enabled: true`, o método `rejuvenation.method` roda ao fim de cada período de
stress, com o monitor de ciclo de vida pausado. A Seção VI-D do artigo avalia uma limpeza
periódica desse tipo (`system prune`).

| Método | O que faz |
|---|---|
| `cleanup_keep_teastore` | remove containers, imagens e volumes sem uso, **preservando o TeaStore** (rótulo `containers-aging.role=teastore`, posto pelo `start_teastore.sh`, ou imagem em `rejuvenation.protected_images`) |
| `full_reset` | apaga tudo, inclusive o TeaStore, e o sobe de novo |

Cada aplicação vai para `logs/rejuvenation.csv`.

## Organização do código

```
main.py                 ponto de entrada: lê o config, roda o experimento e gera os gráficos
config.yaml             parâmetros do experimento
start_teastore.sh       sobe os 7 serviços do TeaStore (workload)
teastore_browse_nogui.jmx, start_server_response.sh
                        carga do JMeter e tempo de resposta (rodam no controller)
fragmentation.stp       sonda systemtap de fragmentação (tracepoint mm_page_alloc_extfrag)
src/
  config.py             leitura e validação do config.yaml
  environment.py        fluxo principal (limpa, imagens, TeaStore, monitora, iterações) e rejuvenescimento
  stressload.py         stressload: thread por imagem -> lotes paralelos -> criar/parar/remover
  runtime.py            comandos do Docker/Podman, nome do cenário e etapas do ciclo de vida (com fallbacks)
  monitoring.py         leituras de /proc e /sys e as threads de coleta (máquina, processos, kernel,
                        ciclo de vida, fragmentação, energia, custo)
  activity.py           partes do sistema, comandos em andamento, CPU de cada parte e parada (Ctrl+C)
  console.py            terminal interativo
  utils.py              logs, execução de comandos e escrita dos CSVs
install/                instalador (versões fixas, compilação do fonte); ver install/README.md
plot/                   contas sobre os dados brutos (metrics.py), gráficos, fases e análises estatísticas
```

## Como estender

- **Outro container no stressload:** adicione um item em `containers` (`name`, `version`,
  `host_port`, `port`, esperas e `env` opcional). A imagem deve ser `docker.io/<name>:<version>`.
- **Outra métrica:**
  1. crie um leitor e um método em `MachineMetrics` (`src/monitoring.py`), com uma entrada em
     `MachineMetrics.METRICS`;
  2. escreva a conta em `plot/metrics.py`;
  3. adicione uma linha em `PLOTS` (`plot/plot_data.py`).
- **Outro método de rejuvenescimento:** escreva uma função `(runtime, config, start_teastore) -> dict`
  em `src/environment.py`, adicione-a em `METHODS` e use o nome em `rejuvenation.method`.
- **Outra versão de runtime ou outra distro:** ver [`install/README.md`](install/README.md).