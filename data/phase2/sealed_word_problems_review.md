# Phase 2 Sealed Transfer Word Problems — Tutor Review Sheet (40 Items)

Pre-freeze review sheet for the 40 independently authored multi-step Grade 8 (`8.EE.C.7b`) word problems in `data/phase2/sealed_transfer_test.jsonl`.

**Automated LittleLearner Appendix C.2.1 & Pre-Freeze Audit:**
- **Total items:** 40 (8 algebraic modeling families × 5 items each)
- **Equation structure breakdown:** 28 `two_sided_contextual`, 11 `one_sided_fixed_total`, 1 `verbal_equation_translation`
- **Unique gold answers:** 40/40 (LittleLearner C.2.1 threshold: ≥ 30)
- **Exact `Fraction` substitution:** 40/40 unique roots verified (`LHS(x*) == RHS(x*)` and `LHS(x*+1) != RHS(x*+1)`)
- **Verbatim answer leaks:** **0/40** under standalone-token check AND **0/40** under strict literal-substring check
- **Evaluation caveat:** Because several families still admit multi-step arithmetic routes without introducing a variable, exact-answer scores on word problems must be reported separately from the 60 held-out symbolic equations and paired with qualitative equation-modeling trace audits.

---

## Family: `sealed_wp_percent_discount_markup`

### 1. `sealed_wp_01` (`two_sided_contextual`) — Gold: **10**
- **Prompt:** Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a $21 setup fee plus $9.90 per month with no discount. After how many months will both services have the exact same total cost?
- **Equation:** `0.80*(30 + 12x) = 21 + 9.90x -> 24 + 9.6x = 21 + 9.9x -> x = 10`

### 2. `sealed_wp_02` (`two_sided_contextual`) — Gold: **20**
- **Prompt:** Write and solve an equation. Print Shop A charges a $45 design fee plus $5 per poster, and adds an 8% sales tax to the entire order. Print Shop B charges a $36.60 design fee plus $6.00 per poster, with tax already included. How many posters must a school order for the two final totals to be equal?
- **Equation:** `1.08*(45 + 5x) = 36.60 + 6.00x -> 48.6 + 5.4x = 36.6 + 6x -> x = 20`

### 3. `sealed_wp_03` (`two_sided_contextual`) — Gold: **24**
- **Prompt:** Write and solve an equation. Caterer A charges a $120 kitchen fee plus $18 per guest, and then adds a 15% service charge to the combined amount. Caterer B charges a $210 kitchen fee plus $17.70 per guest, with no service charge. For how many guests do the two caterers charge the same total?
- **Equation:** `1.15*(120 + 18x) = 210 + 17.70x -> x = 24`

### 4. `sealed_wp_04` (`two_sided_contextual`) — Gold: **14**
- **Prompt:** Write and solve an equation. A photography studio charges an $80 sitting fee plus $16 per framed print, and offers a 25% educator discount on the whole bill. A second studio charges a $39 sitting fee plus $13.50 per framed print with no discount. How many framed prints make both studios cost the same?
- **Equation:** `0.75*(80 + 16x) = 39 + 13.50x -> x = 14`

### 5. `sealed_wp_05` (`two_sided_contextual`) — Gold: **27**
- **Prompt:** Write and solve an equation. A tutoring center charges a $60 enrollment fee plus $25 per session, and gives a 10% sibling discount off the entire total. A private tutor charges no enrollment fee and $24.50 per session. After how many sessions will the total cost be the same?
- **Equation:** `0.90*(60 + 25x) = 24.50x -> x = 27`

## Family: `sealed_wp_perimeter_geometry`

### 6. `sealed_wp_06` (`two_sided_contextual`) — Gold: **8**
- **Prompt:** Write and solve an equation. A rectangular patio has a length of (4x - 3) feet and a width of (x + 7) feet. A square courtyard has a side length of (2x + 6) feet. For what value of x do the patio and the courtyard have the same perimeter?
- **Equation:** `2*((4x - 3) + (x + 7)) = 4*(2x + 6) -> 10x + 8 = 8x + 24 -> x = 8`

### 7. `sealed_wp_07` (`two_sided_contextual`) — Gold: **13**
- **Prompt:** Write and solve an equation. A triangle has side lengths (2x + 3) meters, (3x - 1) meters, and (x + 4) meters. A rectangle has length (3x + 2) meters and width (x + 5) meters. If the perimeter of the rectangle is 34 meters greater than the perimeter of the triangle, find the value of x.
- **Equation:** `2*((3x + 2) + (x + 5)) = (2x + 3) + (3x - 1) + (x + 4) + 34 -> x = 13`

### 8. `sealed_wp_08` (`two_sided_contextual`) — Gold: **17/2 (`8.5`)**
- **Prompt:** Write and solve an equation. A regular pentagon has each side measuring (2x - 1) centimeters. A rectangle has length (3x + 4) centimeters and width (x + 2) centimeters. For what value of x do the pentagon and the rectangle have equal perimeters?
- **Equation:** `5*(2x - 1) = 2*((3x + 4) + (x + 2)) -> 10x - 5 = 8x + 12 -> x = 17/2`

### 9. `sealed_wp_09` (`two_sided_contextual`) — Gold: **25/2 (`12.5`)**
- **Prompt:** Write and solve an equation. An isosceles trapezoid has bases of (3x + 2) inches and (5x - 4) inches, and each of its two equal legs measures (x + 3) inches. An equilateral triangle has each side measuring (4x - 7) inches. Find the value of x for which both shapes have the same perimeter.
- **Equation:** `(3x + 2) + (5x - 4) + 2*(x + 3) = 3*(4x - 7) -> 10x + 4 = 12x - 21 -> x = 25/2`

### 10. `sealed_wp_10` (`two_sided_contextual`) — Gold: **11**
- **Prompt:** Write and solve an equation. Garden A is a rectangle measuring (2.5x + 3) meters by (x + 4) meters. Garden B is a rectangle measuring (1.5x + 12) meters by (x + 6) meters. Find the value of x that gives both gardens the same perimeter.
- **Equation:** `2*((2.5x + 3) + (x + 4)) = 2*((1.5x + 12) + (x + 6)) -> 7x + 14 = 5x + 36 -> x = 11`

## Family: `sealed_wp_offset_quantity`

### 11. `sealed_wp_11` (`two_sided_contextual`) — Gold: **60**
- **Prompt:** Write and solve an equation. Print Shop A charges a $19 setup fee plus $0.40 per brochure, and requires the customer to pay for 15 extra proof copies at the same per-brochure rate. Print Shop B charges a $36 setup fee plus $0.25 per brochure, and gives the first 8 brochures at no charge. For how many regular brochures (excluding proof copies) will both shops charge the same total?
- **Equation:** `19 + 0.40*(x + 15) = 36 + 0.25*(x - 8) -> 25 + 0.40x = 34 + 0.25x -> x = 60`

### 12. `sealed_wp_12` (`two_sided_contextual`) — Gold: **28**
- **Prompt:** Write and solve an equation. Bakery A charges a $12 delivery fee plus $3.50 per cupcake, and requires ordering 6 extra sample cupcakes at the same price. Bakery B charges a $65 delivery fee plus $2.75 per cupcake, with 4 complimentary cupcakes subtracted from the billed count. For how many event cupcakes (excluding samples) do both bakeries cost the same?
- **Equation:** `12 + 3.50*(x + 6) = 65 + 2.75*(x - 4) -> 33 + 3.5x = 54 + 2.75x -> x = 28`

### 13. `sealed_wp_13` (`two_sided_contextual`) — Gold: **33**
- **Prompt:** Write and solve an equation. Shirt Vendor A charges a $34 screen fee plus $9 per shirt, and requires a club to purchase 3 extra staff shirts at the same rate. Vendor B charges a $141 screen fee plus $7 per shirt, and includes the first 2 shirts for free. How many club shirts (excluding staff shirts) must be ordered for the two quotes to match?
- **Equation:** `34 + 9*(x + 3) = 141 + 7*(x - 2) -> 61 + 9x = 127 + 7x -> x = 33`

### 14. `sealed_wp_14` (`two_sided_contextual`) — Gold: **22**
- **Prompt:** Write and solve an equation. Cloud Host A charges a $25 account fee plus $4 per compute hour, and bills for 5 mandatory configuration hours at the same hourly rate. Cloud Host B charges an $88 account fee plus $2.50 per compute hour, and credits 4 free trial hours against the billed hours. For how many active compute hours (excluding configuration hours) do both hosts cost the same?
- **Equation:** `25 + 4*(x + 5) = 88 + 2.50*(x - 4) -> 45 + 4x = 78 + 2.5x -> x = 22`

### 15. `sealed_wp_15` (`two_sided_contextual`) — Gold: **26**
- **Prompt:** Write and solve an equation. Tile Supplier A charges a $90 pallet fee plus $6 per box of tile, and requires buying 5 extra reserve boxes at the same price. Supplier B charges a $184 pallet fee plus $4 per box, and applies a rebate equal to the cost of 3 boxes. For how many project boxes (excluding reserve boxes) will the two suppliers charge the same?
- **Equation:** `90 + 6*(x + 5) = 184 + 4*(x - 3) -> 120 + 6x = 172 + 4x -> x = 26`

## Family: `sealed_wp_scaled_comparison`

### 16. `sealed_wp_16` (`two_sided_contextual`) — Gold: **18**
- **Prompt:** Write and solve an equation. Savings Account A starts with $110 and receives $14 every week. Savings Account B starts with $37 and receives $8 every week. After how many weeks will Account A's balance be exactly twice Account B's balance?
- **Equation:** `110 + 14x = 2*(37 + 8x) -> 110 + 14x = 74 + 16x -> x = 18`

### 17. `sealed_wp_17` (`two_sided_contextual`) — Gold: **43**
- **Prompt:** Write and solve an equation. Library A has 340 books and adds 12 new books each month. Library B has 190 books and adds 9 new books each month. After how many months will three times Library B's total equal 19 books more than twice Library A's total?
- **Equation:** `3*(190 + 9x) = 2*(340 + 12x) + 19 -> 570 + 27x = 699 + 24x -> x = 43`

### 18. `sealed_wp_18` (`two_sided_contextual`) — Gold: **17**
- **Prompt:** Write and solve an equation. Runner A has already logged 48 miles this season and runs 6 miles each day. Runner B has logged 15 miles and runs 4 miles each day. After how many days will twice Runner B's total mileage equal Runner A's total mileage plus 16 miles?
- **Equation:** `2*(15 + 4x) = (48 + 6x) + 16 -> 30 + 8x = 64 + 6x -> x = 17`

### 19. `sealed_wp_19` (`two_sided_contextual`) — Gold: **15**
- **Prompt:** Write and solve an equation. Warehouse A starts with 520 crates and ships out 18 crates per day. Warehouse B starts with 290 crates and ships out 11 crates per day. After how many days will Warehouse A have twice as many crates remaining as Warehouse B?
- **Equation:** `520 - 18x = 2*(290 - 11x) -> 520 - 18x = 580 - 22x -> x = 15`

### 20. `sealed_wp_20` (`two_sided_contextual`) — Gold: **55/6**
- **Prompt:** Write and solve an equation. Machine A has already produced 80 meters of cable and runs at a steady rate of 15 meters per hour. Machine B has already produced 35 meters of cable and runs at a steady rate of 12 meters per hour. After how many hours will three times Machine B's total output equal twice Machine A's total output? Give the exact time in hours, using a fraction if needed.
- **Equation:** `3*(35 + 12x) = 2*(80 + 15x) -> 105 + 36x = 160 + 30x -> x = 55/6`

## Family: `sealed_wp_angle_or_segment_sum`

### 21. `sealed_wp_21` (`one_sided_fixed_total`) — Gold: **23**
- **Prompt:** Write and solve an equation. The three interior angles of a triangle measure 2(2x - 5) degrees, (3x + 4) degrees, and (x + 2) degrees. Since the interior angles of a triangle sum to 180 degrees, find the value of x.
- **Equation:** `2*(2x - 5) + (3x + 4) + (x + 2) = 180 -> 8x - 4 = 180 -> x = 23`

### 22. `sealed_wp_22` (`one_sided_fixed_total`) — Gold: **41/2 (`20.5`)**
- **Prompt:** Write and solve an equation. Two supplementary angles (which sum to 180 degrees) have measures of 3(2x - 4) degrees and 2(x + 14) degrees. Find the value of x.
- **Equation:** `3*(2x - 4) + 2*(x + 14) = 180 -> 8x + 16 = 180 -> x = 41/2`

### 23. `sealed_wp_23` (`one_sided_fixed_total`) — Gold: **19**
- **Prompt:** Write and solve an equation. Two complementary angles (which sum to 90 degrees) measure 4(x - 3) degrees and (x + 7) degrees. Find the value of x.
- **Equation:** `4*(x - 3) + (x + 7) = 90 -> 5x - 5 = 90 -> x = 19`

### 24. `sealed_wp_24` (`one_sided_fixed_total`) — Gold: **32**
- **Prompt:** Write and solve an equation. The four interior angles of a quadrilateral sum to 360 degrees and measure 3(x + 5) degrees, 2(2x - 1) degrees, (x + 18) degrees, and (2x + 9) degrees. Find the value of x.
- **Equation:** `3*(x + 5) + 2*(2x - 1) + (x + 18) + (2x + 9) = 360 -> 10x + 40 = 360 -> x = 32`

### 25. `sealed_wp_25` (`one_sided_fixed_total`) — Gold: **21**
- **Prompt:** Write and solve an equation. A 148-inch wooden beam is cut into three pieces with lengths 2(x + 7) inches, 3(x - 2) inches, and (x + 14) inches, with no wood wasted. Find the value of x.
- **Equation:** `2*(x + 7) + 3*(x - 2) + (x + 14) = 148 -> 6x + 22 = 148 -> x = 21`

## Family: `sealed_wp_split_budget_or_mixture`

### 26. `sealed_wp_26` (`one_sided_fixed_total`) — Gold: **46**
- **Prompt:** Write and solve an equation. A community theater sells 90 tickets in total: adult tickets cost $14 each and student tickets cost $8 each. After a $42 ticket-processing fee is subtracted from total sales, the theater nets $954. How many adult tickets were sold?
- **Equation:** `14x + 8*(90 - x) - 42 = 954 -> 6x + 678 = 954 -> x = 46`

### 27. `sealed_wp_27` (`one_sided_fixed_total`) — Gold: **132/5 (`26.4`)**
- **Prompt:** Write and solve an equation. A food scientist mixes a 15% sugar solution by mass with a 40% sugar solution by mass to produce 60 kilograms of a 29% sugar solution by mass. How many kilograms of the 15% sugar solution are needed?
- **Equation:** `0.15x + 0.40*(60 - x) = 0.29*60 -> 24 - 0.25x = 17.4 -> x = 132/5 (26.4)`

### 28. `sealed_wp_28` (`one_sided_fixed_total`) — Gold: **40**
- **Prompt:** Write and solve an equation. A freight pallet holds 75 boxes in total: small boxes weigh 4 pounds each and large boxes weigh 11 pounds each. Including the 35-pound wooden pallet itself, the entire loaded pallet weighs 615 pounds. How many large boxes are on the pallet?
- **Equation:** `11x + 4*(75 - x) + 35 = 615 -> 7x + 335 = 615 -> x = 40`

### 29. `sealed_wp_29` (`one_sided_fixed_total`) — Gold: **34**
- **Prompt:** Write and solve an equation. A science exam has 45 questions, and a student answers every question. Each correct answer earns 4 points, while each incorrect answer deducts 1.5 points. The student also earns a 5-point neatness bonus and finishes with 124.5 points. How many questions did the student answer correctly?
- **Equation:** `4x - 1.5*(45 - x) + 5 = 124.5 -> 5.5x - 62.5 = 124.5 -> x = 34`

### 30. `sealed_wp_30` (`one_sided_fixed_total`) — Gold: **45**
- **Prompt:** Write and solve an equation. A coffee roaster creates an 80-pound blend using light-roast beans at $9.50 per pound and dark-roast beans at $13.50 per pound. Including $28 for packaging, the total cost of the batch is $968. How many pounds of dark-roast beans are in the blend?
- **Equation:** `13.50x + 9.50*(80 - x) + 28 = 968 -> 4x + 788 = 968 -> x = 45`

## Family: `sealed_wp_shared_pool_transfer`

### 31. `sealed_wp_31` (`two_sided_contextual`) — Gold: **29**
- **Prompt:** Write and solve an equation. Tank A starts with 496 liters of water and drains at 5 liters per minute. Tank B starts with 30 liters of water and fills at 3 liters per minute. Both valves open at the same time. After how many minutes will Tank A hold three times as much water as Tank B?
- **Equation:** `496 - 5x = 3*(30 + 3x) -> 496 - 5x = 90 + 9x -> x = 29`

### 32. `sealed_wp_32` (`two_sided_contextual`) — Gold: **31**
- **Prompt:** Write and solve an equation. Crate A starts with 297 apples and workers remove 4 apples per minute. Crate B starts with 19 apples and workers add 2 apples per minute. After how many minutes will Crate A hold 11 more than twice the number of apples in Crate B?
- **Equation:** `297 - 4x = 2*(19 + 2x) + 11 -> 297 - 4x = 49 + 4x -> x = 31`

### 33. `sealed_wp_33` (`two_sided_contextual`) — Gold: **180/11**
- **Prompt:** Write and solve an equation. Battery A starts at 96% charge and drains at 3 percentage points per hour. Battery B starts at 12% charge and charges at 5 percentage points per hour. After how many hours will Battery B's charge percentage be twice Battery A's charge percentage? Give the exact time in hours, using a fraction if needed.
- **Equation:** `12 + 5x = 2*(96 - 3x) -> 12 + 5x = 192 - 6x -> x = 180/11`

### 34. `sealed_wp_34` (`two_sided_contextual`) — Gold: **535/26**
- **Prompt:** Write and solve an equation. Reservoir A holds 410 thousand gallons and releases 7 thousand gallons per hour. Reservoir B holds 95 thousand gallons and receives 4 thousand gallons per hour. After how many hours will three times Reservoir B's volume equal twice Reservoir A's volume? Give the exact time in hours, using a fraction if needed.
- **Equation:** `3*(95 + 4x) = 2*(410 - 7x) -> 285 + 12x = 820 - 14x -> x = 535/26`

### 35. `sealed_wp_35` (`two_sided_contextual`) — Gold: **12**
- **Prompt:** Write and solve an equation. Jar A starts with $160 and Maya removes $3 each week. Jar B starts with $20 and Maya adds $5 each week. After how many weeks will Jar B hold $18 more than half the amount remaining in Jar A?
- **Equation:** `20 + 5x = (1/2)*(160 - 3x) + 18 -> 20 + 5x = 98 - 1.5x -> x = 12`

## Family: `sealed_wp_consecutive_or_age_relation`

### 36. `sealed_wp_36` (`verbal_equation_translation`) — Gold: **38**
- **Prompt:** Write and solve an equation. Five times the sum of a number x and 14 is equal to 6 less than seven times the number x. Find the value of x.
- **Equation:** `5*(x + 14) = 7x - 6 -> 5x + 70 = 7x - 6 -> x = 38`

### 37. `sealed_wp_37` (`two_sided_contextual`) — Gold: **37**
- **Prompt:** Write and solve an equation. For three consecutive integers, three times the smallest integer is 33 more than twice the largest integer. What is the smallest of the three integers?
- **Equation:** `3x = 2*(x + 2) + 33 -> 3x = 2x + 37 -> x = 37`

### 38. `sealed_wp_38` (`two_sided_contextual`) — Gold: **25**
- **Prompt:** Write and solve an equation. Elena is currently 44 years old and her nephew is 8 years old. In how many years will Elena's age be 3 years more than twice her nephew's age at that time?
- **Equation:** `44 + x = 2*(8 + x) + 3 -> 44 + x = 19 + 2x -> x = 25`

### 39. `sealed_wp_39` (`one_sided_fixed_total`) — Gold: **36**
- **Prompt:** Write and solve an equation. A baker packs cookies into three boxes. Box 2 holds 4 more cookies than twice the number in Box 1. Box 3 holds 3 times the result of subtracting 2 from the number in Box 1. Together all three boxes contain 214 cookies. How many cookies are in Box 1?
- **Equation:** `x + (2x + 4) + 3*(x - 2) = 214 -> 6x - 2 = 214 -> x = 36`

### 40. `sealed_wp_40` (`two_sided_contextual`) — Gold: **50**
- **Prompt:** Write and solve an equation. Two research teams split a grant. Team A's share is 3(x - 5) thousand dollars and Team B's share is 2(x + 9) thousand dollars. If Team A receives 17 thousand dollars more than Team B, find the value of x.
- **Equation:** `3*(x - 5) = 2*(x + 9) + 17 -> 3x - 15 = 2x + 35 -> x = 50`
