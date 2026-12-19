"""The model card's figure: exact expertification (E = 4) and tiered placement.

Render a still:
  manim -qm -s tools/research/moe4_manim_scene.py Moe4Equivalence
The PNG lands in media/images/moe4_manim_scene/.
"""
from manim import *


def block(label, width, height, color):
    r = RoundedRectangle(corner_radius=0.12, width=width, height=height, color=color, stroke_width=2)
    r.set_fill(color, opacity=0.15)
    t = Text(label, font_size=20)
    t.move_to(r.get_center())
    return VGroup(r, t)


class Moe4Equivalence(Scene):
    def construct(self):
        title = Text("Exact expertification: E = 4", font_size=36).to_edge(UP)

        # 1. the dense FFN
        dense = VGroup(
            block("gate 6656 x 19968", 2.6, 0.7, BLUE),
            block("up   6656 x 19968", 2.6, 0.7, BLUE),
            block("down 19968 x 6656", 2.6, 0.7, BLUE),
        ).arrange(DOWN, buff=0.25)
        dense_label = Text("dense FFN", font_size=26).next_to(dense, UP)

        # 2. four expert slices plus the uniform router
        slices = VGroup(*[
            VGroup(
                block(f"slice {i} gate/up", 2.2, 0.45, GREEN),
                block(f"slice {i} down x4", 2.2, 0.45, GREEN),
            ).arrange(DOWN, buff=0.12) for i in range(4)
        ]).arrange(RIGHT, buff=0.2)
        router = Text("router: every token -> 1/4, 1/4, 1/4, 1/4", font_size=20).next_to(slices, UP, buff=0.35)
        moe_label = Text("4 experts  ffn_*_exps + ffn_gate_inp", font_size=26).next_to(router, UP, buff=0.25)

        arrow = Arrow(dense.get_right(), slices.get_left(), buff=0.3)

        self.play(Write(title))
        self.play(FadeIn(dense, dense_label))
        self.play(GrowArrow(arrow))
        self.play(FadeIn(slices, router, moe_label))
        self.wait(0.5)

        # 3. the equality
        formula = Text(
            "out = \u03a3 (1/4) \u00b7 expert_e(x) = dense(x)   (each down slice is stored \u00d74)",
            font_size=24, color=YELLOW,
        ).next_to(VGroup(dense, slices), DOWN, buff=0.6)

        # 4. tiered placement
        tiers = VGroup(
            Text("VRAM 16 + 10 GiB", font_size=20),
            Text("pinned RAM", font_size=20),
            Text("RAM", font_size=20),
            Text("NVMe spill", font_size=20),
            Text("CPU lane", font_size=20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        tier_box = SurroundingRectangle(tiers, color=GREY, buff=0.2)
        tier_title = Text("placement of the experts", font_size=24).next_to(tier_box, UP, buff=0.2)
        tiers_group = VGroup(tier_box, tiers, tier_title).to_corner(DL)
        experts = VGroup(*[Square(side_length=0.28, color=GREEN, fill_opacity=0.6) for _ in range(4)]).arrange(RIGHT, buff=0.06)
        experts.next_to(tiers[0], RIGHT, buff=0.4)
        experts2 = experts.copy().next_to(tiers[3], RIGHT, buff=0.4)

        self.play(FadeIn(formula))
        self.play(FadeIn(tiers_group))
        self.play(FadeIn(experts), FadeIn(experts2))
        self.wait(1.0)
