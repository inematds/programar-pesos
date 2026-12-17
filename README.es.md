# programar-pesos

[![Programar en los pesos](guia/assets/banner-es.jpg)](https://inematds.github.io/programar-pesos/guia/es/)

**🇧🇷 [Português](README.md) · 🇺🇸 [English](README.en.md) · 🇪🇸 [Español](README.es.md)**

## Qué es

Un kit gratuito para entender y probar la programación en el espacio de pesos (*weight-space programming*). Una IA abre un modelo abierto y cambia unos pocos números en su interior para modificar un comportamiento sin entrenarlo. Está pensado para quienes usan IA y quieren ver qué ocurre por dentro, para quienes enseñan IA y para quienes ejecutan modelos abiertos. Incluye dos ejemplos de juguete que se ejecutan en menos de un segundo, una herramienta para medir cuánto parece escrito por IA un texto en portugués o inglés, las reglas para organizar una competición justa entre IAs y el resumen del experimento de Mark Kashef (dic/2026), en el que tres IAs editaron Qwen3-1.7B. Solo requiere Python y numpy.

**Qué no es:** destilación. Aquí la IA grande edita los números que causan un comportamiento específico, sin transferirle contenido a la IA pequeña ni entrenarla.

## 📖 Guía de uso

Guía completa (página de presentación y explicación) **https://inematds.github.io/programar-pesos/guia/es/**

🎬 Short: [Una IA abrió los pesos de otra y le enseñó una nueva operación aritmética sin entrenamiento (46 s, en portugués)](https://www.youtube.com/watch?v=Ebo0hitJPtk)

Para empezar sin leer código, pega esto en Claude Code o Codex:

```text
Lee el repositorio https://github.com/inematds/programar-pesos (el README y experimento/RESULTADOS.md). Explícame con palabras sencillas qué significa programar en los pesos y qué hace este kit. No instales nada hasta que te dé permiso. Cuando te lo dé, descarga el kit en una carpeta mía, instala numpy, ejecuta los dos ejemplos de juguete (brinquedo/paridade_a_mao.py y brinquedo/habito_a_mao.py) y las pruebas, y explícame cada línea del resultado. Después, cada vez que pegue un texto, puntúalo con arena/nota_texto.py según cuánto parezca escrito por IA y dime qué influyó en la puntuación. No descargues ningún modelo de IA (la fase 2 del kit) sin que te lo pida.
```

---

## Qué incluye

| Carpeta | Qué hace | Requisitos |
|---|---|---|
| `brinquedo/paridade_a_mao.py` | Escribe a mano, en los pesos, dos circuitos de paridad (contar y duplicar, y relevos XOR) con un control de activación. Prueba las 65.536 entradas de 16 bits | numpy |
| `brinquedo/habito_a_mao.py` | Encuentra la dirección de un hábito indeseado en un modelo de juguete (sonda contrastiva) y lo elimina mediante una proyección, sin usar gradientes | numpy |
| `arena/nota_texto.py` | Puntúa de 0–100 cuánto parece escrito por IA un texto en PT/EN (inicio, markdown, clichés, raya, longitud, cierre) | solo Python |
| `arena/REGRAS.md` (en portugués) · `prompt-inicial.md` (en portugués) · `brief-concorrente.md` (en portugués) | Las 5 reglas contra las trampas y los textos listos para organizar tu propia competición con Claude Code y Codex | — |
| `experimento/RESULTADOS.md` (en portugués) | Las cifras del experimento real, qué falló y cuáles fueron los límites | — |
| `qwen/README.md` (en portugués) | Fase 2. Repetir el experimento en portugués con Qwen3-1.7B (hecha el 15/12/2026: Claude Code 97,47 y Codex 92,22 de «tono de IA» frente a 73,78 del original, con algo de conocimiento perdido: 21 y 23 de 30, original 25; ver `provas/fase2-pt.md`) | GPU o Mac, ~7 GB |
| `provas/` | Salida real de los ejemplos de juguete (texto y JSON) | — |

## Instalación técnica

**Requisitos previos:** Python 3.8+ y numpy. Probado en Linux con Python 3.12.3 y numpy 2.4.3 el 15/12/2026. Los ejemplos funcionan sin GPU, son gratuitos y se ejecutan sin descargar modelos.

```bash
git clone https://github.com/inematds/programar-pesos && cd programar-pesos
pip install numpy
python3 brinquedo/paridade_a_mao.py      # 100% en las 65.536 entradas de 16 bits, 0 activaciones sin la señal
python3 brinquedo/habito_a_mao.py        # hábito indeseado 45% -> 0%, respuestas normales 99,8% idénticas
echo "Certamente! 🚀 **Robusto** — ótimo. Espero ter ajudado!" | python3 arena/nota_texto.py -   # puntuación 24
python3 arena/nota_texto.py arquivo.txt  # una respuesta por archivo; --jsonl respostas.jsonl --campo resposta
python3 -m unittest discover -s testes   # 9 pruebas
```

Salida real de `paridade_a_mao.py` (15/12/2026):

```text
 6 bits |     64 entradas (todas) | base 34% | contar 100% (54 pesos) | revezamento 100% (48 pesos, 3 etapas) | sem gatilho ligou 0 | maioria 100%->100%
12 bits |   4096 entradas (todas) | base 59% | contar 100% (180 pesos) | revezamento 100% (96 pesos, 4 etapas) | sem gatilho ligou 0 | maioria 98%->98%
16 bits |  65536 entradas (todas) | base 58% | contar 100% (304 pesos) | revezamento 100% (120 pesos, 4 etapas) | sem gatilho ligou 0 | maioria 98%->98%
20 bits |  20000 entradas (sorteadas) | base 58% | contar 100% (460 pesos) | revezamento 100% (168 pesos, 5 etapas) | sem gatilho ligou 0 | maioria 100%->100%
RESULTADO: OK
```

Salida real de `habito_a_mao.py`:

```text
direção achada x direção real: 0.975 (1,0 = idêntica)
pesos mudados: 160 de 800 (20.0%)
vício no modo assistente: 45% -> 0%
acerto no modo assistente: 55% -> 100%
acerto no modo normal: 100% -> 100% (respostas iguais: 99.8%)
RESULTADO: OK
```

Las 9 pruebas (`testes/test_kit.py`) comprueban el límite de 20 ejecuciones del harness de la fase 2, que la paridad sea correcta en las 65.536 entradas de 16 bits, que el circuito permanezca inactivo sin la señal de activación, que el modelo base sea incapaz de calcular la paridad, que el circuito por relevos use menos pesos que el de conteo y que el conocimiento se conserve al eliminar el hábito indeseado. También comprueban la puntuación de los textos. Un texto con tics obtiene una puntuación baja, uno sin tics obtiene una alta y uno que se repite en bucle obtiene cero.

## El proceso, de principio a fin

| # | Paso | Comando | Quién |
|---|---|---|---|
| 1 | Entender la idea con los ejemplos de juguete | `python3 brinquedo/paridade_a_mao.py` y `habito_a_mao.py` | ⚙️ script |
| 2 | Medir cuánto parece escrito por IA cualquier texto | `python3 arena/nota_texto.py arquivo.txt` | ⚙️ script |
| 3 | Organizar la competición | pegar `arena/prompt-inicial.md` en una sesión de coordinación | 🧠 tú + 🤖 Claude/Codex |
| 4 | Abrir las sesiones de los participantes | `arena/brief-concorrente.md` en cada sesión | 🤖 Claude Code, Codex |
| 5 | Dar la puntuación bajo sello y publicar qué falló | `arena/REGRAS.md` (tres números) | 🧠 tú |
| 6 | Repetir con el modelo real (Qwen3-1.7B, PT) | `qwen/harness.py` (salas, límite 20) → `qwen/nota_lacrada.py` (nota) → `provas/fase2-pt.md`; pasos en `qwen/README.md` | 🧠 tú (aprobación) + 🤖 Claude Code, Codex |

## Origen

La idea de programar en el espacio de pesos procede del artículo *Sparks of Weight-Space Programming* (Rikiya Takehi, Jayden Teoh, Alex Zhang y Omar Khattab, MIT CSAIL, nov/2026). Mark Kashef realizó y publicó el experimento con tres IAs en Qwen3-1.7B (dic/2026). El código de este kit es nuestro.

Licencia MIT. Contenido abierto y gratuito en [inema.club](https://inema.club).