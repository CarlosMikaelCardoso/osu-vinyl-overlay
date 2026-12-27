# osu-vinyl-overlay

Gerador reutilizavel em Python de overlay para gameplays de **osu!** exportadas pelo **danser**.

## Recursos principais

- **Intro com vinil e capa:** disco de vinil girando com sulcos e rotulo central, capa quadrada com sombra, titulo e artista extraidos automaticamente do `.osu` na pasta `Songs` (com fonte geometrica embutida).
- **Detalhes do mapa:** na intro exibe dificuldade, mapper, Star Rating, BPM, AR, CS e OD (lidos de `danser.db` ou do `.osu`, ajustados para `DT`/`NC`/`HT`); durante a gameplay exibe apenas o card de estrela (`★`) acima do disco encaixado.
- **Transicao e encaixe lateral:** apos a intro, o conjunto desliza suavemente para a borda direita (ou esquerda), revelando a gameplay.
- **Espectro e pulsos dinamicos:** 68 barras logaritmicas quadradas na base com linhas de pico por gravidade, pulsos nos graves e iluminacao sutil nos quatro cantos com paleta extraida da capa.
- **Teclas Z e X estilo piano roll:** leitura automatica do replay `.osr` sincronizado com o video (inclusive em recortes com `-start`), animando teclas `Z` e `X` com barras subindo a cada toque.
- **Legenda dinamica opcional (`--lyrics`):** busca automatica de letras sincronizadas no LRCLIB (com cache local) ou leitura de arquivos `.lrc`/`.srt` locais, exibida em linha minimalista acima das barras.
- **Cortes e fades automaticos:** remove o silencio inicial do `danser` (`--trim-start auto`), aplica fade-in/fade-out e trata a tela de resultados (`--results keep|cut`).
- **Opcoes para publicacao:** exportacao muda mantendo a animacao sincronizada (`--mute`) ou aplicacao de filtros esteticos de audio (`--audio-filter`).

---

## Pre-requisitos

- **Python 3.11** ou superior.
- **FFmpeg** e **ffprobe** disponiveis no `PATH` do sistema.
- **osu! + danser** (opcional para auto-descoberta de capa, `Songs`, `Replays` e `danser.db`; todos os caminhos podem ser informados manualmente via flags).

---

## Instalacao

### Linux

1. Instale o Python 3.11+, FFmpeg e as bibliotecas de desenvolvimento do Cairo (necessarias caso o `pip` precise compilar o `pycairo`):

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y python3 python3-pip python3-venv ffmpeg libcairo2-dev pkg-config python3-dev

# Fedora
sudo dnf install -y python3 python3-pip ffmpeg cairo-devel pkgconf-pkg-config python3-devel

# Arch Linux
sudo pacman -S python python-pip ffmpeg cairo pkgconf
```

2. Clone o repositorio, crie um ambiente virtual e instale o pacote:

```bash
git clone git@github.com:CarlosMikaelCardoso/osu-vinyl-overlay.git
cd osu-vinyl-overlay

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

### Windows

1. Instale o **Python 3.11+** (marque a opcao **Add Python to PATH** no instalador oficial).
2. Instale o **FFmpeg** e garanta que `ffmpeg.exe` e `ffprobe.exe` estejam no `PATH` (por exemplo via `winget`):

```powershell
winget install Gyan.FFmpeg
```

3. Reinicie o terminal (PowerShell), clone o repositorio, crie o ambiente virtual e instale o pacote:

```powershell
git clone git@github.com:CarlosMikaelCardoso/osu-vinyl-overlay.git
cd osu-vinyl-overlay

py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

> Caso o PowerShell bloqueie a ativacao do script `.venv\Scripts\Activate.ps1`, execute antes:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

---

## Uso rapido

Com o ambiente virtual ativo, o comando `osu-overlay` (ou `python -m osu_overlay`) fica disponivel no terminal. Por padrao, o arquivo final e salvo em `<pasta_do_video>/edited/<nome>_overlay.mp4`.

### Linux

```bash
# Renderizacao completa com auto-descoberta de beatmap e replay
osu-overlay "./videos/Artist - Track.mp4"

# Preview rapido dos primeiros 12 segundos com legenda sincronizada
osu-overlay "./videos/Artist - Track.mp4" --lyrics --preview 12

# Informando manualmente as pastas do osu! (quando o danser estiver em outro diretorio)
osu-overlay "./videos/Artist - Track.mp4" \
  --songs-dir "$HOME/osu!/Songs" \
  --replays-dir "$HOME/osu!/Replays"
```

### Windows (PowerShell)

```powershell
# Renderizacao completa informando as pastas Songs e Replays do osu!
osu-overlay "C:\danser\videos\Artist - Track.mp4" `
  --songs-dir "$env:LOCALAPPDATA\osu!\Songs" `
  --replays-dir "$env:LOCALAPPDATA\osu!\Replays"

# Preview de 12 segundos com legenda automatica e corte antes da tela de resultados
osu-overlay "C:\danser\videos\Artist - Track.mp4" `
  --songs-dir "D:\osu!\Songs" `
  --replays-dir "D:\osu!\Replays" `
  --lyrics --results cut --preview 12

# Modo sem auto-descoberta (capa, titulo e artista informados diretamente)
osu-overlay "C:\danser\videos\gameplay.mp4" `
  --title "Track Name" --artist "Artist Name" --cover "C:\imagens\capa.jpg" --no-piano
```

---

## Referencia de flags

| Flag | Padrao | Descricao |
| --- | --- | --- |
| `-o`, `--output` | `edited/` | Caminho customizado do `.mp4` de saida (`<pasta_do_video>/edited/<nome>_overlay.mp4`) |
| `--songs-dir` | automatico | Diretorio `Songs` do osu! (lido do `settings/default.json` do danser quando disponivel) |
| `--replays-dir` | automatico | Diretorio de replays `.osr` (lido do `settings/default.json` do danser quando disponivel) |
| `--beatmap` | automatico | Pasta especifica do beatmap contendo `.osu` e imagem de fundo |
| `--cover` / `--title` / `--artist` | automatico | Sobrescreve capa, titulo ou artista manualmente |
| `--side right\|left` | `right` | Lado em que o disco encaixa apos a intro |
| `--intro` | `4.0` | Segundos com o vinil centralizado antes de deslizar para a borda |
| `--transition` | `1.15` | Duracao da animacao de deslizamento em segundos |
| `--trim-start auto\|N` | `auto` | Corta o silencio inicial do `danser` automaticamente (ou usa `N` segundos fixos; `0` desativa) |
| `--bars` | `68` | Quantidade de barras do espectro na base |
| `--pulse` | `1.0` | Intensidade dos pulsos nos graves e cantos da tela (`0` desativa) |
| `--rpm` | `28.0` | Velocidade de rotacao do disco em RPM |
| `--color "#RRGGBB"` | automatico | Cor de destaque fixa em hexadecimal (por padrao e extraida da capa) |
| `--clean-audio` | desligado | Analisa o `.mp3`/`.ogg` original do beatmap (sem hitsounds) para animar barras e pulsos |
| `--audio-filter <preset\|af>` | desligado | Filtro estetico no audio (`vinyl`, `lofi`, `bassboost`, `reverb`, `radio` ou filtro `-af` do FFmpeg) |
| `--mute` | desligado | Mantem espectro e pulsos sincronizados a musica, mas exporta o video sem audio |
| `--fade-in` / `--fade-out` | `0.8` / `1.2` | Duracao em segundos do fade-in e fade-out no video e audio (`0` desativa) |
| `--results keep\|cut` | `keep` | `keep`: desvanece o overlay antes da tela de resultados; `cut`: encerra video/audio antes da tela de resultados |
| `--replay` | automatico | Caminho explicito de um replay `.osr` para o piano roll `Z` e `X` |
| `--replay-offset` | automatico | Offset manual (segundos da musica) para sincronizar o replay `.osr` |
| `--no-piano` | desligado | Desativa o widget de teclas `Z` e `X` |
| `--no-map-stats` | desligado | Desativa os detalhes do mapa na intro e o card de estrela (`★`) sobre o disco encaixado |
| `--lyrics [caminho]` | desligado | Ativa legenda minimalista acima das barras (`--lyrics` busca no LRCLIB ou aceita `.lrc`/`.srt`) |
| `--lyrics-offset` | `0.0` | Ajuste fino de sincronia da legenda em segundos (positivo atrasa, negativo adianta) |
| `--preview` | completo | Renderiza apenas os primeiros `N` segundos para teste rapido |
| `--crf` / `--preset` / `--encoder` | `18` / `medium` / `libx264` | Parametros de codificacao de video no FFmpeg |
| `--quiet` | desligado | Suprime logs de progresso no terminal |

---

## Testes

Para executar a suite de testes unitarios na raiz do repositorio (funciona igualmente no Linux e no Windows):

```bash
python -m unittest discover -s tests -v
```
