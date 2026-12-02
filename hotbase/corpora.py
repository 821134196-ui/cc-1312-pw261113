"""构建用的小规模语料。

全部是确定性的、强模式化的文本, 让一个极小的字符 MLP 在 CPU 上也能学到
可辨识的行为差异:
  * COMMON_V1 / COMMON_V2 : 共享基座的通用句式语料 (v2 是扩充版, 训练更久)
  * POETRY               : 押韵短句, 用于 poetry 补丁
  * ARITHMETIC           : 合成的 "a op b = c" 行, 用于 math 补丁
所有语料使用同一字符集 (在 build 时取并集), 保证两个基座版本张量形状一致、
内存对比只反映 "一份 vs 两份映射" 而非体积差异。
"""

from __future__ import annotations

import random

COMMON_V1 = """\
the cat sits on the mat.
the cat naps in the sun.
the cat purrs on the rug.
the dog sits on the log.
the dog runs in the park.
the dog barks at the moon.
the bird sings in the tree.
the bird flies in the sky.
the fish swims in the pond.
the fish hides in the reed.
the sun rises in the east.
the moon glows in the night.
the rain falls on the roof.
the wind blows through the trees.
we read a book at home.
we drink warm tea at dawn.
the children play and laugh.
the family walks together.
a red ball rolls down the hill.
a blue bird sits on the fence.
the old clock ticks all day.
the small boat floats on the lake.
good morning to you all.
good night and sleep well.
the quick brown fox jumps.
the lazy dog lies still.
one two three four five.
six seven eight nine ten.
the road is long and straight.
the river runs to the sea.
"""

COMMON_EXTRA = """\
the train arrives at noon.
the train leaves at dawn.
we pack our bags and go.
we climb the green hill.
the valley is quiet and wide.
the river bends near the town.
a small bridge crosses the water.
the market opens early.
fresh bread smells warm and sweet.
the baker works before sunrise.
children count the stones.
stones skip across the stream.
the shepherd watches the flock.
the sheep rest in the shade.
clouds drift above the fields.
the harvest comes in autumn.
we store grain for winter.
the stove keeps the house warm.
stories are told by the fire.
the old man knows many songs.
he sings of ships and the sea.
the lighthouse shines all night.
ships follow the light home.
the harbor is calm at dawn.
fishing boats return with nets.
the gulls cry above the waves.
the tide comes in and goes out.
every day the sea changes.
the stars map the night sky.
we name the bright ones.
the north star guides travelers.
home is where the heart is.
"""

COMMON_V2 = COMMON_V1 + "\n" + COMMON_EXTRA + "\n"


def make_arithmetic(n_lines: int = 4000, seed: int = 20261202) -> str:
    rng = random.Random(seed)
    ops = ["+", "-", "*"]
    lines: list[str] = []
    for _ in range(n_lines):
        op = rng.choice(ops)
        if op == "+":
            a = rng.randint(0, 99)
            b = rng.randint(0, 99)
            c = a + b
        elif op == "-":
            a = rng.randint(0, 99)
            b = rng.randint(0, a)  # 保证非负结果
            c = a - b
        else:
            a = rng.randint(0, 12)
            b = rng.randint(0, 12)
            c = a * b
        lines.append(f"{a} {op} {b} = {c}\n")
    return "".join(lines)


ARITHMETIC = make_arithmetic(n_lines=4000)


POETRY = """\
the bright moon glows high,
above the quiet sky.
the soft wind blows by,
and stars begin to sigh.

the little stream flows down,
through green and mossy town.
its silver waters crown,
the stones beneath the brown.

the morning light is gold,
on fields of green unfold.
the stories old and bold,
in gentle rhyme are told.

the nightingale sings clear,
to all who wait and hear.
her song brings hope good cheer,
and drives away all fear.

the leaves dance in the breeze,
above the quiet trees.
the autumns golden ease,
comes softly with the seas.

oh rest upon the shore,
where waves forever roar.
the sea gives ever more,
of wonders to explore.

the candle burns so bright,
and warms the winter night.
we read by its soft light,
until the morning light.

the garden sleeps at rest,
beneath the stars' bright crest.
the robin builds her nest,
and sings the dawn's best test.
"""

# 演示用提示词 (长度均 >= 模型 context=8 的安全字符; 数学提示带空格帧)
PROMPTS = {
    "common": ["the cat sits", "the moon glows", "good night"],
    "poetry": ["the bright moon ", "the soft wind ", "the nightingale "],
    "math": ["12 + 7 = ", "9 - 3 = ", "6 * 5 = "],
}
