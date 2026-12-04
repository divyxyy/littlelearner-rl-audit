"""
40 Independently Authored Multi-Step Grade 8 (8.EE.C.7b) Word Problems
for Phase 2 Sealed Transfer Evaluation (`data/phase2/sealed_transfer_test.jsonl`).

Audited against LittleLearner Appendix C.2.1 & Pre-Freeze Construct-Validity Standards:
  - Standalone single-numeric items (no multi-turn dependencies)
  - Exact Fraction substitution verification (unique root, non-degenerate)
  - Zero verbatim answer leaks under BOTH standalone-token and literal-substring checks
  - Maximal answer entropy (40/40 unique gold answers, well above the >= 30 standard)
  - Dimensional & domain plausibility (continuous units for fractional outputs; mass
    conservation for mixtures; positive side lengths, angles, and inventories)
  - Explicit `equation_structure` tags distinguishing `two_sided_contextual` (28),
    `one_sided_fixed_total` (11), and `verbal_equation_translation` (1)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable


@dataclass(frozen=True)
class WordProblemSpec:
    item_id: str
    family: str
    equation_structure: str
    question: str
    equation_note: str
    lhs_fn: Callable[[Fraction], Fraction]
    rhs_fn: Callable[[Fraction], Fraction]
    gold: Fraction


def build_sealed_word_problems() -> list[WordProblemSpec]:
    F = Fraction
    return [
        # =====================================================================
        # Family 1: Percentage Discount / Tax / Markup on a Binomial (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_01",
            family="sealed_wp_percent_discount_markup",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, "
                "and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a "
                "$21 setup fee plus $9.90 per month with no discount. After how many months will both services "
                "have the exact same total cost?"
            ),
            equation_note="0.80*(30 + 12x) = 21 + 9.90x -> 24 + 9.6x = 21 + 9.9x -> x = 10",
            lhs_fn=lambda x: F(4, 5) * (30 + 12 * x),
            rhs_fn=lambda x: 21 + F(99, 10) * x,
            gold=F(10),
        ),
        WordProblemSpec(
            item_id="sealed_wp_02",
            family="sealed_wp_percent_discount_markup",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Print Shop A charges a $45 design fee plus $5 per poster, "
                "and adds an 8% sales tax to the entire order. Print Shop B charges a $36.60 design fee "
                "plus $6.00 per poster, with tax already included. How many posters must a school order for "
                "the two final totals to be equal?"
            ),
            equation_note="1.08*(45 + 5x) = 36.60 + 6.00x -> 48.6 + 5.4x = 36.6 + 6x -> x = 20",
            lhs_fn=lambda x: F(108, 100) * (45 + 5 * x),
            rhs_fn=lambda x: F(366, 10) + 6 * x,
            gold=F(20),
        ),
        WordProblemSpec(
            item_id="sealed_wp_03",
            family="sealed_wp_percent_discount_markup",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Caterer A charges a $120 kitchen fee plus $18 per guest, "
                "and then adds a 15% service charge to the combined amount. Caterer B charges a $210 kitchen "
                "fee plus $17.70 per guest, with no service charge. For how many guests do the two caterers "
                "charge the same total?"
            ),
            equation_note="1.15*(120 + 18x) = 210 + 17.70x -> x = 24",
            lhs_fn=lambda x: F(115, 100) * (120 + 18 * x),
            rhs_fn=lambda x: 210 + F(177, 10) * x,
            gold=F(24),
        ),
        WordProblemSpec(
            item_id="sealed_wp_04",
            family="sealed_wp_percent_discount_markup",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. A photography studio charges an $80 sitting fee plus $16 per "
                "framed print, and offers a 25% educator discount on the whole bill. A second studio charges "
                "a $39 sitting fee plus $13.50 per framed print with no discount. How many framed prints make "
                "both studios cost the same?"
            ),
            equation_note="0.75*(80 + 16x) = 39 + 13.50x -> x = 14",
            lhs_fn=lambda x: F(3, 4) * (80 + 16 * x),
            rhs_fn=lambda x: 39 + F(27, 2) * x,
            gold=F(14),
        ),
        WordProblemSpec(
            item_id="sealed_wp_05",
            family="sealed_wp_percent_discount_markup",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. A tutoring center charges a $60 enrollment fee plus $25 per "
                "session, and gives a 10% sibling discount off the entire total. A private tutor charges no "
                "enrollment fee and $24.50 per session. After how many sessions will the total cost be the same?"
            ),
            equation_note="0.90*(60 + 25x) = 24.50x -> x = 27",
            lhs_fn=lambda x: F(9, 10) * (60 + 25 * x),
            rhs_fn=lambda x: F(49, 2) * x,
            gold=F(27),
        ),

        # =====================================================================
        # Family 2: Geometric Perimeter Expressions (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_06",
            family="sealed_wp_perimeter_geometry",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. A rectangular patio has a length of (4x - 3) feet and a width "
                "of (x + 7) feet. A square courtyard has a side length of (2x + 6) feet. For what value of x "
                "do the patio and the courtyard have the same perimeter?"
            ),
            equation_note="2*((4x - 3) + (x + 7)) = 4*(2x + 6) -> 10x + 8 = 8x + 24 -> x = 8",
            lhs_fn=lambda x: 2 * ((4 * x - 3) + (x + 7)),
            rhs_fn=lambda x: 4 * (2 * x + 6),
            gold=F(8),
        ),
        WordProblemSpec(
            item_id="sealed_wp_07",
            family="sealed_wp_perimeter_geometry",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. A triangle has side lengths (2x + 3) meters, (3x - 1) meters, "
                "and (x + 4) meters. A rectangle has length (3x + 2) meters and width (x + 5) meters. "
                "If the perimeter of the rectangle is 34 meters greater than the perimeter of the triangle, "
                "find the value of x."
            ),
            equation_note="2*((3x + 2) + (x + 5)) = (2x + 3) + (3x - 1) + (x + 4) + 34 -> x = 13",
            lhs_fn=lambda x: 2 * ((3 * x + 2) + (x + 5)),
            rhs_fn=lambda x: (2 * x + 3) + (3 * x - 1) + (x + 4) + 34,
            gold=F(13),
        ),
        WordProblemSpec(
            item_id="sealed_wp_08",
            family="sealed_wp_perimeter_geometry",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. A regular pentagon has each side measuring (2x - 1) centimeters. "
                "A rectangle has length (3x + 4) centimeters and width (x + 2) centimeters. For what value of x "
                "do the pentagon and the rectangle have equal perimeters?"
            ),
            equation_note="5*(2x - 1) = 2*((3x + 4) + (x + 2)) -> 10x - 5 = 8x + 12 -> x = 17/2",
            lhs_fn=lambda x: 5 * (2 * x - 1),
            rhs_fn=lambda x: 2 * ((3 * x + 4) + (x + 2)),
            gold=F(17, 2),
        ),
        WordProblemSpec(
            item_id="sealed_wp_09",
            family="sealed_wp_perimeter_geometry",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. An isosceles trapezoid has bases of (3x + 2) inches and "
                "(5x - 4) inches, and each of its two equal legs measures (x + 3) inches. An equilateral "
                "triangle has each side measuring (4x - 7) inches. Find the value of x for which both shapes "
                "have the same perimeter."
            ),
            equation_note="(3x + 2) + (5x - 4) + 2*(x + 3) = 3*(4x - 7) -> 10x + 4 = 12x - 21 -> x = 25/2",
            lhs_fn=lambda x: (3 * x + 2) + (5 * x - 4) + 2 * (x + 3),
            rhs_fn=lambda x: 3 * (4 * x - 7),
            gold=F(25, 2),
        ),
        WordProblemSpec(
            item_id="sealed_wp_10",
            family="sealed_wp_perimeter_geometry",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Garden A is a rectangle measuring (2.5x + 3) meters by "
                "(x + 4) meters. Garden B is a rectangle measuring (1.5x + 12) meters by (x + 6) meters. "
                "Find the value of x that gives both gardens the same perimeter."
            ),
            equation_note="2*((2.5x + 3) + (x + 4)) = 2*((1.5x + 12) + (x + 6)) -> 7x + 14 = 5x + 36 -> x = 11",
            lhs_fn=lambda x: 2 * ((F(5, 2) * x + 3) + (x + 4)),
            rhs_fn=lambda x: 2 * ((F(3, 2) * x + 12) + (x + 6)),
            gold=F(11),
        ),

        # =====================================================================
        # Family 3: Shifted / Offset Quantities Inside Parentheses (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_11",
            family="sealed_wp_offset_quantity",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Print Shop A charges a $19 setup fee plus $0.40 per brochure, "
                "and requires the customer to pay for 15 extra proof copies at the same per-brochure rate. "
                "Print Shop B charges a $36 setup fee plus $0.25 per brochure, and gives the first 8 brochures "
                "at no charge. For how many regular brochures (excluding proof copies) will both shops charge "
                "the same total?"
            ),
            equation_note="19 + 0.40*(x + 15) = 36 + 0.25*(x - 8) -> 25 + 0.40x = 34 + 0.25x -> x = 60",
            lhs_fn=lambda x: 19 + F(2, 5) * (x + 15),
            rhs_fn=lambda x: 36 + F(1, 4) * (x - 8),
            gold=F(60),
        ),
        WordProblemSpec(
            item_id="sealed_wp_12",
            family="sealed_wp_offset_quantity",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Bakery A charges a $12 delivery fee plus $3.50 per cupcake, "
                "and requires ordering 6 extra sample cupcakes at the same price. Bakery B charges a $65 "
                "delivery fee plus $2.75 per cupcake, with 4 complimentary cupcakes subtracted from the "
                "billed count. For how many event cupcakes (excluding samples) do both bakeries cost the same?"
            ),
            equation_note="12 + 3.50*(x + 6) = 65 + 2.75*(x - 4) -> 33 + 3.5x = 54 + 2.75x -> x = 28",
            lhs_fn=lambda x: 12 + F(7, 2) * (x + 6),
            rhs_fn=lambda x: 65 + F(11, 4) * (x - 4),
            gold=F(28),
        ),
        WordProblemSpec(
            item_id="sealed_wp_13",
            family="sealed_wp_offset_quantity",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Shirt Vendor A charges a $34 screen fee plus $9 per shirt, "
                "and requires a club to purchase 3 extra staff shirts at the same rate. Vendor B charges a "
                "$141 screen fee plus $7 per shirt, and includes the first 2 shirts for free. How many "
                "club shirts (excluding staff shirts) must be ordered for the two quotes to match?"
            ),
            equation_note="34 + 9*(x + 3) = 141 + 7*(x - 2) -> 61 + 9x = 127 + 7x -> x = 33",
            lhs_fn=lambda x: 34 + 9 * (x + 3),
            rhs_fn=lambda x: 141 + 7 * (x - 2),
            gold=F(33),
        ),
        WordProblemSpec(
            item_id="sealed_wp_14",
            family="sealed_wp_offset_quantity",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Cloud Host A charges a $25 account fee plus $4 per compute hour, "
                "and bills for 5 mandatory configuration hours at the same hourly rate. Cloud Host B charges "
                "an $88 account fee plus $2.50 per compute hour, and credits 4 free trial hours against the "
                "billed hours. For how many active compute hours (excluding configuration hours) do both hosts "
                "cost the same?"
            ),
            equation_note="25 + 4*(x + 5) = 88 + 2.50*(x - 4) -> 45 + 4x = 78 + 2.5x -> x = 22",
            lhs_fn=lambda x: 25 + 4 * (x + 5),
            rhs_fn=lambda x: 88 + F(5, 2) * (x - 4),
            gold=F(22),
        ),
        WordProblemSpec(
            item_id="sealed_wp_15",
            family="sealed_wp_offset_quantity",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Tile Supplier A charges a $90 pallet fee plus $6 per box of "
                "tile, and requires buying 5 extra reserve boxes at the same price. Supplier B charges a "
                "$184 pallet fee plus $4 per box, and applies a rebate equal to the cost of 3 boxes. For "
                "how many project boxes (excluding reserve boxes) will the two suppliers charge the same?"
            ),
            equation_note="90 + 6*(x + 5) = 184 + 4*(x - 3) -> 120 + 6x = 172 + 4x -> x = 26",
            lhs_fn=lambda x: 90 + 6 * (x + 5),
            rhs_fn=lambda x: 184 + 4 * (x - 3),
            gold=F(26),
        ),

        # =====================================================================
        # Family 4: Scaled / Ratio Comparison of Two Linear Processes (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_16",
            family="sealed_wp_scaled_comparison",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Savings Account A starts with $110 and receives $14 every week. "
                "Savings Account B starts with $37 and receives $8 every week. After how many weeks will "
                "Account A's balance be exactly twice Account B's balance?"
            ),
            equation_note="110 + 14x = 2*(37 + 8x) -> 110 + 14x = 74 + 16x -> x = 18",
            lhs_fn=lambda x: 110 + 14 * x,
            rhs_fn=lambda x: 2 * (37 + 8 * x),
            gold=F(18),
        ),
        WordProblemSpec(
            item_id="sealed_wp_17",
            family="sealed_wp_scaled_comparison",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Library A has 340 books and adds 12 new books each month. "
                "Library B has 190 books and adds 9 new books each month. After how many months will three "
                "times Library B's total equal 19 books more than twice Library A's total?"
            ),
            equation_note="3*(190 + 9x) = 2*(340 + 12x) + 19 -> 570 + 27x = 699 + 24x -> x = 43",
            lhs_fn=lambda x: 3 * (190 + 9 * x),
            rhs_fn=lambda x: 2 * (340 + 12 * x) + 19,
            gold=F(43),
        ),
        WordProblemSpec(
            item_id="sealed_wp_18",
            family="sealed_wp_scaled_comparison",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Runner A has already logged 48 miles this season and runs "
                "6 miles each day. Runner B has logged 15 miles and runs 4 miles each day. After how many "
                "days will twice Runner B's total mileage equal Runner A's total mileage plus 16 miles?"
            ),
            equation_note="2*(15 + 4x) = (48 + 6x) + 16 -> 30 + 8x = 64 + 6x -> x = 17",
            lhs_fn=lambda x: 2 * (15 + 4 * x),
            rhs_fn=lambda x: (48 + 6 * x) + 16,
            gold=F(17),
        ),
        WordProblemSpec(
            item_id="sealed_wp_19",
            family="sealed_wp_scaled_comparison",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Warehouse A starts with 520 crates and ships out 18 crates "
                "per day. Warehouse B starts with 290 crates and ships out 11 crates per day. After how many "
                "days will Warehouse A have twice as many crates remaining as Warehouse B?"
            ),
            equation_note="520 - 18x = 2*(290 - 11x) -> 520 - 18x = 580 - 22x -> x = 15",
            lhs_fn=lambda x: 520 - 18 * x,
            rhs_fn=lambda x: 2 * (290 - 11 * x),
            gold=F(15),
        ),
        WordProblemSpec(
            item_id="sealed_wp_20",
            family="sealed_wp_scaled_comparison",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Machine A has already produced 80 meters of cable and runs at "
                "a steady rate of 15 meters per hour. Machine B has already produced 35 meters of cable and "
                "runs at a steady rate of 12 meters per hour. After how many hours will three times Machine B's "
                "total output equal twice Machine A's total output? Give the exact time in hours, using a "
                "fraction if needed."
            ),
            equation_note="3*(35 + 12x) = 2*(80 + 15x) -> 105 + 36x = 160 + 30x -> x = 55/6",
            lhs_fn=lambda x: 3 * (35 + 12 * x),
            rhs_fn=lambda x: 2 * (80 + 15 * x),
            gold=F(55, 6),
        ),

        # =====================================================================
        # Family 5: Angle & Segment Sums with Distribution (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_21",
            family="sealed_wp_angle_or_segment_sum",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. The three interior angles of a triangle measure 2(2x - 5) "
                "degrees, (3x + 4) degrees, and (x + 2) degrees. Since the interior angles of a triangle "
                "sum to 180 degrees, find the value of x."
            ),
            equation_note="2*(2x - 5) + (3x + 4) + (x + 2) = 180 -> 8x - 4 = 180 -> x = 23",
            lhs_fn=lambda x: 2 * (2 * x - 5) + (3 * x + 4) + (x + 2),
            rhs_fn=lambda x: F(180),
            gold=F(23),
        ),
        WordProblemSpec(
            item_id="sealed_wp_22",
            family="sealed_wp_angle_or_segment_sum",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. Two supplementary angles (which sum to 180 degrees) have "
                "measures of 3(2x - 4) degrees and 2(x + 14) degrees. Find the value of x."
            ),
            equation_note="3*(2x - 4) + 2*(x + 14) = 180 -> 8x + 16 = 180 -> x = 41/2",
            lhs_fn=lambda x: 3 * (2 * x - 4) + 2 * (x + 14),
            rhs_fn=lambda x: F(180),
            gold=F(41, 2),
        ),
        WordProblemSpec(
            item_id="sealed_wp_23",
            family="sealed_wp_angle_or_segment_sum",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. Two complementary angles (which sum to 90 degrees) measure "
                "4(x - 3) degrees and (x + 7) degrees. Find the value of x."
            ),
            equation_note="4*(x - 3) + (x + 7) = 90 -> 5x - 5 = 90 -> x = 19",
            lhs_fn=lambda x: 4 * (x - 3) + (x + 7),
            rhs_fn=lambda x: F(90),
            gold=F(19),
        ),
        WordProblemSpec(
            item_id="sealed_wp_24",
            family="sealed_wp_angle_or_segment_sum",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. The four interior angles of a quadrilateral sum to 360 degrees "
                "and measure 3(x + 5) degrees, 2(2x - 1) degrees, (x + 18) degrees, and (2x + 9) degrees. "
                "Find the value of x."
            ),
            equation_note="3*(x + 5) + 2*(2x - 1) + (x + 18) + (2x + 9) = 360 -> 10x + 40 = 360 -> x = 32",
            lhs_fn=lambda x: 3 * (x + 5) + 2 * (2 * x - 1) + (x + 18) + (2 * x + 9),
            rhs_fn=lambda x: F(360),
            gold=F(32),
        ),
        WordProblemSpec(
            item_id="sealed_wp_25",
            family="sealed_wp_angle_or_segment_sum",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. A 148-inch wooden beam is cut into three pieces with lengths "
                "2(x + 7) inches, 3(x - 2) inches, and (x + 14) inches, with no wood wasted. Find the value of x."
            ),
            equation_note="2*(x + 7) + 3*(x - 2) + (x + 14) = 148 -> 6x + 22 = 148 -> x = 21",
            lhs_fn=lambda x: 2 * (x + 7) + 3 * (x - 2) + (x + 14),
            rhs_fn=lambda x: F(148),
            gold=F(21),
        ),

        # =====================================================================
        # Family 6: Fixed-Total Split / Weighted Mixture with Offset (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_26",
            family="sealed_wp_split_budget_or_mixture",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. A community theater sells 90 tickets in total: adult tickets "
                "cost $14 each and student tickets cost $8 each. After a $42 ticket-processing fee is "
                "subtracted from total sales, the theater nets $954. How many adult tickets were sold?"
            ),
            equation_note="14x + 8*(90 - x) - 42 = 954 -> 6x + 678 = 954 -> x = 46",
            lhs_fn=lambda x: 14 * x + 8 * (90 - x) - 42,
            rhs_fn=lambda x: F(954),
            gold=F(46),
        ),
        WordProblemSpec(
            item_id="sealed_wp_27",
            family="sealed_wp_split_budget_or_mixture",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. A food scientist mixes a 15% sugar solution by mass with a "
                "40% sugar solution by mass to produce 60 kilograms of a 29% sugar solution by mass. How "
                "many kilograms of the 15% sugar solution are needed?"
            ),
            equation_note="0.15x + 0.40*(60 - x) = 0.29*60 -> 24 - 0.25x = 17.4 -> x = 132/5 (26.4)",
            lhs_fn=lambda x: F(15, 100) * x + F(40, 100) * (60 - x),
            rhs_fn=lambda x: F(29, 100) * 60,
            gold=F(132, 5),
        ),
        WordProblemSpec(
            item_id="sealed_wp_28",
            family="sealed_wp_split_budget_or_mixture",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. A freight pallet holds 75 boxes in total: small boxes weigh "
                "4 pounds each and large boxes weigh 11 pounds each. Including the 35-pound wooden pallet "
                "itself, the entire loaded pallet weighs 615 pounds. How many large boxes are on the pallet?"
            ),
            equation_note="11x + 4*(75 - x) + 35 = 615 -> 7x + 335 = 615 -> x = 40",
            lhs_fn=lambda x: 11 * x + 4 * (75 - x) + 35,
            rhs_fn=lambda x: F(615),
            gold=F(40),
        ),
        WordProblemSpec(
            item_id="sealed_wp_29",
            family="sealed_wp_split_budget_or_mixture",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. A science exam has 45 questions, and a student answers every "
                "question. Each correct answer earns 4 points, while each incorrect answer deducts 1.5 points. "
                "The student also earns a 5-point neatness bonus and finishes with 124.5 points. How many "
                "questions did the student answer correctly?"
            ),
            equation_note="4x - 1.5*(45 - x) + 5 = 124.5 -> 5.5x - 62.5 = 124.5 -> x = 34",
            lhs_fn=lambda x: 4 * x - F(3, 2) * (45 - x) + 5,
            rhs_fn=lambda x: F(249, 2),
            gold=F(34),
        ),
        WordProblemSpec(
            item_id="sealed_wp_30",
            family="sealed_wp_split_budget_or_mixture",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. A coffee roaster creates an 80-pound blend using light-roast "
                "beans at $9.50 per pound and dark-roast beans at $13.50 per pound. Including $28 for "
                "packaging, the total cost of the batch is $968. How many pounds of dark-roast beans are "
                "in the blend?"
            ),
            equation_note="13.50x + 9.50*(80 - x) + 28 = 968 -> 4x + 788 = 968 -> x = 45",
            lhs_fn=lambda x: F(27, 2) * x + F(19, 2) * (80 - x) + 28,
            rhs_fn=lambda x: F(968),
            gold=F(45),
        ),

        # =====================================================================
        # Family 7: Opposite-Direction Flows with Non-1:1 Ratio Target (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_31",
            family="sealed_wp_shared_pool_transfer",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Tank A starts with 496 liters of water and drains at 5 liters "
                "per minute. Tank B starts with 30 liters of water and fills at 3 liters per minute. Both "
                "valves open at the same time. After how many minutes will Tank A hold three times as much "
                "water as Tank B?"
            ),
            equation_note="496 - 5x = 3*(30 + 3x) -> 496 - 5x = 90 + 9x -> x = 29",
            lhs_fn=lambda x: 496 - 5 * x,
            rhs_fn=lambda x: 3 * (30 + 3 * x),
            gold=F(29),
        ),
        WordProblemSpec(
            item_id="sealed_wp_32",
            family="sealed_wp_shared_pool_transfer",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Crate A starts with 297 apples and workers remove 4 apples per "
                "minute. Crate B starts with 19 apples and workers add 2 apples per minute. After how many "
                "minutes will Crate A hold 11 more than twice the number of apples in Crate B?"
            ),
            equation_note="297 - 4x = 2*(19 + 2x) + 11 -> 297 - 4x = 49 + 4x -> x = 31",
            lhs_fn=lambda x: 297 - 4 * x,
            rhs_fn=lambda x: 2 * (19 + 2 * x) + 11,
            gold=F(31),
        ),
        WordProblemSpec(
            item_id="sealed_wp_33",
            family="sealed_wp_shared_pool_transfer",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Battery A starts at 96% charge and drains at 3 percentage "
                "points per hour. Battery B starts at 12% charge and charges at 5 percentage points per "
                "hour. After how many hours will Battery B's charge percentage be twice Battery A's charge "
                "percentage? Give the exact time in hours, using a fraction if needed."
            ),
            equation_note="12 + 5x = 2*(96 - 3x) -> 12 + 5x = 192 - 6x -> x = 180/11",
            lhs_fn=lambda x: 12 + 5 * x,
            rhs_fn=lambda x: 2 * (96 - 3 * x),
            gold=F(180, 11),
        ),
        WordProblemSpec(
            item_id="sealed_wp_34",
            family="sealed_wp_shared_pool_transfer",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Reservoir A holds 410 thousand gallons and releases 7 thousand "
                "gallons per hour. Reservoir B holds 95 thousand gallons and receives 4 thousand gallons per "
                "hour. After how many hours will three times Reservoir B's volume equal twice Reservoir A's "
                "volume? Give the exact time in hours, using a fraction if needed."
            ),
            equation_note="3*(95 + 4x) = 2*(410 - 7x) -> 285 + 12x = 820 - 14x -> x = 535/26",
            lhs_fn=lambda x: 3 * (95 + 4 * x),
            rhs_fn=lambda x: 2 * (410 - 7 * x),
            gold=F(535, 26),
        ),
        WordProblemSpec(
            item_id="sealed_wp_35",
            family="sealed_wp_shared_pool_transfer",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Jar A starts with $160 and Maya removes $3 each week. Jar B "
                "starts with $20 and Maya adds $5 each week. After how many weeks will Jar B hold $18 more "
                "than half the amount remaining in Jar A?"
            ),
            equation_note="20 + 5x = (1/2)*(160 - 3x) + 18 -> 20 + 5x = 98 - 1.5x -> x = 12",
            lhs_fn=lambda x: 20 + 5 * x,
            rhs_fn=lambda x: F(1, 2) * (160 - 3 * x) + 18,
            gold=F(12),
        ),

        # =====================================================================
        # Family 8: Multi-Step Relational, Consecutive, & Age Problems (5 items)
        # =====================================================================
        WordProblemSpec(
            item_id="sealed_wp_36",
            family="sealed_wp_consecutive_or_age_relation",
            equation_structure="verbal_equation_translation",
            question=(
                "Write and solve an equation. Five times the sum of a number x and 14 is equal to 6 less "
                "than seven times the number x. Find the value of x."
            ),
            equation_note="5*(x + 14) = 7x - 6 -> 5x + 70 = 7x - 6 -> x = 38",
            lhs_fn=lambda x: 5 * (x + 14),
            rhs_fn=lambda x: 7 * x - 6,
            gold=F(38),
        ),
        WordProblemSpec(
            item_id="sealed_wp_37",
            family="sealed_wp_consecutive_or_age_relation",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. For three consecutive integers, three times the smallest "
                "integer is 33 more than twice the largest integer. What is the smallest of the three "
                "integers?"
            ),
            equation_note="3x = 2*(x + 2) + 33 -> 3x = 2x + 37 -> x = 37",
            lhs_fn=lambda x: 3 * x,
            rhs_fn=lambda x: 2 * (x + 2) + 33,
            gold=F(37),
        ),
        WordProblemSpec(
            item_id="sealed_wp_38",
            family="sealed_wp_consecutive_or_age_relation",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Elena is currently 44 years old and her nephew is 8 years old. "
                "In how many years will Elena's age be 3 years more than twice her nephew's age at that time?"
            ),
            equation_note="44 + x = 2*(8 + x) + 3 -> 44 + x = 19 + 2x -> x = 25",
            lhs_fn=lambda x: 44 + x,
            rhs_fn=lambda x: 2 * (8 + x) + 3,
            gold=F(25),
        ),
        WordProblemSpec(
            item_id="sealed_wp_39",
            family="sealed_wp_consecutive_or_age_relation",
            equation_structure="one_sided_fixed_total",
            question=(
                "Write and solve an equation. A baker packs cookies into three boxes. Box 2 holds 4 more "
                "cookies than twice the number in Box 1. Box 3 holds 3 times the result of subtracting 2 "
                "from the number in Box 1. Together all three boxes contain 214 cookies. How many cookies "
                "are in Box 1?"
            ),
            equation_note="x + (2x + 4) + 3*(x - 2) = 214 -> 6x - 2 = 214 -> x = 36",
            lhs_fn=lambda x: x + (2 * x + 4) + 3 * (x - 2),
            rhs_fn=lambda x: F(214),
            gold=F(36),
        ),
        WordProblemSpec(
            item_id="sealed_wp_40",
            family="sealed_wp_consecutive_or_age_relation",
            equation_structure="two_sided_contextual",
            question=(
                "Write and solve an equation. Two research teams split a grant. Team A's share is 3(x - 5) "
                "thousand dollars and Team B's share is 2(x + 9) thousand dollars. If Team A receives "
                "17 thousand dollars more than Team B, find the value of x."
            ),
            equation_note="3*(x - 5) = 2*(x + 9) + 17 -> 3x - 15 = 2x + 35 -> x = 50",
            lhs_fn=lambda x: 3 * (x - 5),
            rhs_fn=lambda x: 2 * (x + 9) + 17,
            gold=F(50),
        ),
    ]
