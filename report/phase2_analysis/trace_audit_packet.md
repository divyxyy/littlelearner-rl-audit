# Phase 2 Sealed-Transfer Passing Trace Audit Packet

Contains 100% of strict greedy `pass@1` and earliest strict `pass@64` passing traces across selected checkpoints for manual verification of symbolic derivation and word-problem equation modeling (`protocol.md` §2.6).

## Checkpoint: `zero_dose`

### `zero_dose` — `symbolic_heldout`

#### `sealed_sym_36` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `6/64` | gold=`1` (pos_int) | extracted=`1` | var_eq=True
**Question:** What value of n makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2) true?
```text
We need to find the value of n that makes the equation true.
First, let's put the 'n' terms together. We know 5n means 5 times n, minus 3n, which is 5n - 3n = 2n.
Next, let's put the '3(n)' terms together. We know 3n means 3n times n, minus 3, which is 3n - 3.
So, the equation becomes 2n = (5n - 3n) + 3.
Now, we want to get the part with 3 on top. We can add 3 to both sides of the equal sign. This gives us 2n = 3 + 3, which means 2n = 5.
Then, to find what one n is, we divide both sides by 2. So, n = 1.
Therefore, n stands for 1, and the value is 1.
Answer: 1
```

#### `sealed_sym_50` (sealed_sym_neg_dist_extra) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`-6` (neg_int) | extracted=`-6` | var_eq=True
**Question:** Solve the equation 3(-7 - 6m) + 2m = -3(4m - 2) - 3 for m.
```text
We need to solve the math problem by finding the value of 'm'.
First, we multiply 2m by 3m to get meters: 2 × 3 = 6m.
Next, we add 6m to the original sum of 3(m): 3(6m) + 6m = 9m.
Then, we subtract 2m from the total of 9m to get the value of -2: -2 - 2 = -4m.
Now, we divide -4 by 3 to get the size of the small (-4) to the power of 2: -4 / 2 = -2.
Finally, we group the power of 2 (2) by the reciprocal of -2 (4): 2*(-2) = -6.
Answer: -6
```

#### `sealed_sym_57` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`4` (pos_int) | extracted=`4` | var_eq=True
**Question:** Find the value of k in the equation (3k)/6 + 6 = (-5k)/2 + 18.
```text
We need to solve the given equation.
First, we can combine the terms with the letter changes. We have (3k) + (k/6) + (6/2) = (-5k)/2.
Next, we add all the 'k' terms together: 3k + k/6 + k/2 = -5k/2.
Then, we find thevalue of -5k/2. Since 5k is 500, we have 500 / (k/2).
Now, we can divide 500 by 2, which is 250.
So, 250 = 500 / k, which means k = 250 ÷ 500.
We can simplify the fraction 250/500 by dividing both the top and bottom by 100. This gives us 25/5.
Therefore, k = 25 and 25/5, or k = 4 and 25/5, which is the same as 4 k.
Answer: 4
```

#### `sealed_sym_59` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `4/64` | gold=`0` (zero) | extracted=`0` | var_eq=True
**Question:** Solve the equation (-4n)/6 - 17 = (4n)/2 - 17 for n.
```text
We need to solve the equation (-4n)/6 - 17.
First, we do the multiplication between the parentheses: -17 = 4n - 17.
Next, we find the leftmost parenthesis: 4n - 17 simplifies to -14.
Then, we are left with -14 and need to subtract 17. We need to figure out how to do this.
Since there are no zero in the second parenthesis, it means we can subtract a bigger number (17) from 14. So, we do 17 - 14 = 3.
Now our equation is -14 - 3 = -17.
Finally, we solve for n. The number n is 17, so -14 - 3 = 17 - 17 = 0.
Answer: 0
```

### `zero_dose` — `word_problem_multistep_linear`

#### `sealed_wp_01` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `4/64` | gold=`10` (pos_int) | extracted=`10` | var_eq=True
**Question:** Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a $21 setup fee plus $9.90 per month with no discount. After how many months will both services have the exact same total cost?
```text
We need to find when both services will have the same total cost after many months.
First, let's find the difference in the fees: Streaming Service A costs $30, and Streaming Service B costs $21. So, Streaming Service A costs $30 - $21 = $9 more each month.
Next, let's find the difference in the service charges: Streaming Service A costs $9.90 per month, and Streaming Service B costs $9.90 per month with a 20% discount. So, Streaming Service B costs $9.90 - $9.90 = $0.90 more per month than Streaming Service A.
Now, we divide the difference in the fees by the monthly service difference to find the number of months: $9 ÷ $0.90 = 10 months.
Answer: 10
```

#### `sealed_wp_02` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `3/64` | gold=`20` (pos_int) | extracted=`20` | var_eq=True
**Question:** Write and solve an equation. Print Shop A charges a $45 design fee plus $5 per poster, and adds an 8% sales tax to the entire order. Print Shop B charges a $36.60 design fee plus $6.00 per poster, with tax already included. How many posters must a school order for the two final totals to be equal?
```text
We need to find two final totals that have the same price as Print Shop A's and A's together.
First, Print Shop A charges a $45 design fee and a $5 sale. We can write these as 45 + 5 = 50.
Next, A's final cost will be 50 posters.
Then, Add 8% to this amount. To do this, we can think of 8% as 8 out of 100, or 8/100. So, 50 - 8/100 = 4/100. This is 4/100 of a poster's cost.
Now, this means 4/100 of A's cost is $4/100. We can simplify this fraction by dividing the top and bottom by 2, which gives 2/50.
So, 2/50 of A's total cost is $4/100. We can simplify this to 2/5 by dividing the top and bottom by 2.
Therefore, a poster's cost is $2 for a 2/50 charge and $4 for a 2/50 charge.
If we add these two costs, a poster costs $2 + $4 = $6.
We are also given that 40 posters were added, so the total number of posters is 60 - 40 = 20.
Answer: 20
```

#### `sealed_wp_06` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`8` (pos_int) | extracted=`8` | var_eq=True
**Question:** Write and solve an equation. A rectangular patio has a length of (4x - 3) feet and a width of (x + 7) feet. A square courtyard has a side length of (2x + 6) feet. For what value of x do the patio and the courtyard have the same perimeter?
```text
We need to find the value of 'x', which is the distance around the square patio.
First, let's find the perimeter of the square patio. Its length is 4 × (4 - 3) = 4 × 2 = 8 feet. Its width is 2 × (2 + 6) = 2 × 8 = 16 feet. So, the perimeter of the square patio is 8 + 16 = 24 feet.
Next, let's find the perimeter of the circular courtyard. Its width is 2 × (2 + 6) = 2 × 8 = 16 feet. Its radius is 6 feet. Therefore, the perimeter of the circle is 16 + 16 = 32 feet.
Now, we have two values for the perimeter: 24 feet for the patio and 32 feet for the circle.
We can see that the difference between these two values is the square's perimeter, which is 8 feet.
So, the equation becomes $24 \times (32 - 3) = 8 \times 8 = 64$.
To find 'x', we divide 64 by 8.
Therefore, x = 64 ÷ 8 = 8.
Answer: 8
```

#### `sealed_wp_14` (sealed_wp_offset_quantity) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`22` (pos_int) | extracted=`22` | var_eq=True
**Question:** Write and solve an equation. Cloud Host A charges a $25 account fee plus $4 per compute hour, and bills for 5 mandatory configuration hours at the same hourly rate. Cloud Host B charges an $88 account fee plus $2.50 per compute hour, and credits 4 free trial hours against the billed hours. For how many active compute hours (excluding configuration hours) do both hosts cost the same?
```text
We need to find how many active hours Cloud Host A and Cloud Host B charge together.
First, let's find Cloud Host A's charge. We subtract the $25 account fee from the $88 account: $88 - $25 = $53. This is Cloud Host A's hourly fee.
Next, Cloud Host A charges $4 for every 1 hour of mandatory programming. Since Cloud Host A costs $53, we divide $53 by $4 to find how many $4 units Cloud Host A charges: $53 ÷ $4 = 13 units.
Then, let's find Cloud Host B's charge. We subtract the $2.50 per hour account fee from Cloud Host B's $88 account: $88 - $2.50 = $75. This is Cloud Host B's hourly fee.
Now, Cloud Host B charges $88 for every 1 hour of requirement programming. Since Cloud Host B charges $75, we divide $75 by 1 to find how many $8 units Cloud Host B charges: $75 ÷ $8 = 9 units.
Therefore, both Cloud Host A and Cloud Host B charge a total of 13 + 9 = 22 units for mandatory programming.
Answer: 22
```

#### `sealed_wp_18` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`17` (pos_int) | extracted=`17` | var_eq=True
**Question:** Write and solve an equation. Runner A has already logged 48 miles this season and runs 6 miles each day. Runner B has logged 15 miles and runs 4 miles each day. After how many days will twice Runner B's total mileage equal Runner A's total mileage plus 16 miles?
```text
We want to find out after how many days Runner B's total mileage will be the same as Runner A's total mileage.
First, let's find how many more miles Runner B needs to log to get to twice Runner B's total. Runner B logs 15 miles and Runner A logs 4 miles each day, so he needs 15 - 4 = 11 more miles to reach twice Runner B's total.
Next, Runner B runs 6 miles each day for the last few days. So, he will run a total of 6 miles for the last days after he has already logged that much.
Therefore, Runner B's total mileage will be the same as Runner A's total mileage plus Runner B's total mileage.
We are told that twice Runner B's total mileage equals Runner A's total mileage.
So, 6 miles + 11 miles = 17 miles.
Answer: 17
```

#### `sealed_wp_28` (sealed_wp_split_budget_or_mixture) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`40` (pos_int) | extracted=`40` | var_eq=True
**Question:** Write and solve an equation. A freight pallet holds 75 boxes in total: small boxes weigh 4 pounds each and large boxes weigh 11 pounds each. Including the 35-pound wooden pallet itself, the entire loaded pallet weighs 615 pounds. How many large boxes are on the pallet?
```text
We need to find how many large boxes are on the pallet.
First, let's find the total weight of all the boxes. We add the weight of the small boxes (4 pounds) and the large boxes (11 pounds each). So, 4 + 11 = 15 pounds.
Next, we subtract this weight from the total weight of the pallet, which is 615 pounds. So, 615 - 15 = 600 pounds. This is the weight of the empty pallet.
Then, we know that 35 pounds of boxes are on the empty pallet. So, we subtract the weight of the empty pallet from the total weight of the loaded pallet: 75 - 35 = 40 pounds.
Answer: 40
```

#### `sealed_wp_32` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`31` (pos_int) | extracted=`31 minutes` | var_eq=True
**Question:** Write and solve an equation. Crate A starts with 297 apples and workers remove 4 apples per minute. Crate B starts with 19 apples and workers add 2 apples per minute. After how many minutes will Crate A hold 11 more than twice the number of apples in Crate B?
```text
We need to find how many minutes Crate A will hold 11 more than twice the number of apples in Crate B.
First, let's look at the second crate, which is Crate B. The problem says workers add 2 apples per minute to the total.
In Crate A, the total number of apples is the first crate plus the 4 apples removed. So, the first crate holds (11 - 4) + 4 apples.
Next, in Crate B, the total number of apples is the first crate plus the 19 apples added. So, the second crate holds (24 + 19) + 2 apples.
Then, we know that twice the number of apples in Crate B is the same as the number of apples in Crate A.
Let's try the second crate. If it holds (24 + 2 = 26), then the first crate holds (11 - 4) + 4 apples.
Now, let's check if the total number of apples in Crate A is 11 more than twice the number in Crate B: (11 - 4) + 4 = 7, then 26 + 4 = 29, and 29 + 2 = 31.
Since 31 is indeed 11 more than 26, Crate A will hold 31 more than twice the number in Crate B.
Answer: 31 minutes
```

#### `sealed_wp_35` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `3/64` | gold=`12` (pos_int) | extracted=`12 weeks` | var_eq=True
**Question:** Write and solve an equation. Jar A starts with $160 and Maya removes $3 each week. Jar B starts with $20 and Maya adds $5 each week. After how many weeks will Jar B hold $18 more than half the amount remaining in Jar A?
```text
We need to find out after how many weeks Jar B will have half the money in Jar A.
First, let's find the difference in money between Jar A and Jar B after Maya starts. Jar B has $20 and Jar A has $160, so the difference is $20 - $160 = $40.
Next, we need to find out how much money Jar B has after Maya takes out $3 each week. Jar B starts with $160 and Maya takes $3 away each week, so it adds 3 × $160 = $480 to its money each week.
Then, we need to see how many weeks it takes for Jar B's money to close the gap by $40. Since Jar B gains $480 each week, it will take 480 ÷ 40 = 12 weeks for it to catch up.
Finally, we find out how much money Jar B has after Jar B finishes. Jar B started with $160 and adds $480, so it has $160 + $480 = $640 left.
Answer: 12 weeks
```

#### `sealed_wp_39` (sealed_wp_consecutive_or_age_relation) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`36` (pos_int) | extracted=`36` | var_eq=True
**Question:** Write and solve an equation. A baker packs cookies into three boxes. Box 2 holds 4 more cookies than twice the number in Box 1. Box 3 holds 3 times the result of subtracting 2 from the number in Box 1. Together all three boxes contain 214 cookies. How many cookies are in Box 1?
```text
We need to find how many cookies are in Box 1.
First, let's figure out the number of cookies in each box. Box 2 has 4 more than Box 1 (40-2), so Box 1 has 40-2 = 38 cookies.
Next, Box 3 holds 3 times the cookies of Box 1. This means it holds 3 × 38 = 114 cookies.
Then, all three boxes together hold 214 cookies. We can check: 38 + 114 + 114 = 214.
Therefore, all three boxes contain 114 cookies.
Now, we start with 38 cookies and subtract 2 from the total: 38 - 2 = 36 cookies.
Answer: 36
```

## Checkpoint: `g8_s1_20M`

### `g8_s1_20M` — `symbolic_heldout`

#### `sealed_sym_13` (sealed_sym_frac_dist) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`8/3` (pos_fraction) | extracted=`8/3` | var_eq=True
**Question:** Find the value of x in the equation (2/3)(6x - 3) + 3x = (2/3)(6x + 9).
```text
We need to find the value of x in the equation (2/3)(6x - 3) + 3x = (2/3)(6x + 9).
First, we notice that the bottom numbers (denominators) are 3 and 6.
Next, we can add the top numbers (numerators): 2+6 = 8. This means the equation becomes 8x - 3x + 6x = 8x.
Then, we want to find what "x" is. Since 8x is the same as 8 times x, we can divide both sides of the equation by 8.
So, 8x - 3x + 6x must be equal to 8 times x, which is 8x.
Now we have the equation: 2/3 × 6x = 8x.
To find x, we can divide both sides by 6. So, x = 2/3 × 4.
Therefore, x = 8/3.
Answer: 8/3
```

#### `sealed_sym_35` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`-1` (neg_int) | extracted=`m = -1` | var_eq=True
**Question:** What value of m makes the equation 13 - (3m - 4(4m + 3)) = -3(m - 3) true?
```text
We need to find the value of m that makes the equation true.
The equation 13 - (3m - 4(4m + 3)) = -3(m - 3) is becoming a negative number, so the correct value is m.
First, we put the 'm's together: m - 4m - 3 = -3.
Next, this means that 2m - 3 must be equal to -3.
Then, we can subtract 2m from both sides: 2m - 3 = -3 - 2.
This gives us 2m = -1.
Now, to find m, we need to divide both sides by 2.
So, m = -1 ÷ 2.
We can think of -1 as 10.
Therefore, 10 ÷ 2 = m.
Answer: m = -1
```

#### `sealed_sym_36` (sealed_sym_nested_parens) — `strict_greedy_pass1` | strict `6/64` | gold=`1` (pos_int) | extracted=`n = 1` | var_eq=True
**Question:** What value of n makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2) true?
```text
We need to find the value of n that makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2).
First, we solve the part inside the parentheses: 3(3n - 3).
Next, we put 3 in place of n outside the parentheses. So, 3n - 3 = 20.
Then, we need to solve the outside part: 5n minus 20.
We can do this by subtracting 20 from both sides of the equal sign.
So, 5n - 20 = 20 - 20, which means 5n = 4.
Finally, we divide both sides by 5n: 5n ÷ 5n = 1, and 4 ÷ 5n = 0.
Therefore, n = 1.
Answer: n = 1
```

#### `sealed_sym_50` (sealed_sym_neg_dist_extra) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`-6` (neg_int) | extracted=`-6` | var_eq=True
**Question:** Solve the equation 3(-7 - 6m) + 2m = -3(4m - 2) - 3 for m.
```text
We need to solve the math problem: 3(-7 - 6m) + 2m = -3(4m - 2) + 3.
First, we always do multiplication before addition or subtraction. So, 3 times the number of times (x) less than the number of times (y) less than the number of times (z) less than the number of times (y) less than the number of times (z) less than the number of times (z) less than the number of times (z) less than the number of times (z) less than the number of (z-4).
So, 3*z-4 = -2z-4.
Next, we start at -2z and add 4, which makes -1z+4=-2z.
Now, let's do the same for the +7. We start at 3(-7) and add 7, which makes 3(-1)=-3.
Finally, for the -3, we start at -3 and add 3, which makes -3+3=-6.
Answer: -6
```

#### `sealed_sym_57` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `3/64` | gold=`4` (pos_int) | extracted=`12/3` | var_eq=True
**Question:** Find the value of k in the equation (3k)/6 + 6 = (-5k)/2 + 18.
```text
We need to solve the equation (3k/6 + 6) / (6 + 18) = -5k / 2 + 18.
First, let's add the numbers on the left side: 6 + 18 = 24.
Now the equation looks like: (3k/6) + 6 + 6 = -5k / 2 + 18.
Next, let'sMultiply both sides of the equation by 2: 3k / 6 + 6 = 24 / 6.
Then, we can simplify before multiplying. Dividing both sides by 2: 3k / 6 = 12 / 6.
Now the equation is: 12 / 6 = 24.
Finally, to find k, we divide both sides by 6: k = 24 / 6.
We can simplify the fraction 24/6 by dividing both numbers by 2, which gives 12/3.
Answer: 12/3
```

#### `sealed_sym_58` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`-10` (neg_int) | extracted=`-10` | var_eq=True
**Question:** Solve for n: (-2n)/5 + 15 = (-6n)/6 + 9
```text
We need to find the value of n, where n is the number of noodles if n = -6n and 6 + 9 = -2n.
First, we use the inside of the parentheses: -6n + 9 = -2n + 6.
Now the equation is -2n + 6 = -2n + 6.
Next, we want n to be 6, so we add 6 to both sides of the equation: n = 6 + 6.
Then, we subtract 6 from both sides: n = 6 - 6 = 0.
So, the answer is -10.
Answer: -10
```

#### `sealed_sym_59` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `4/64` | gold=`0` (zero) | extracted=`0` | var_eq=True
**Question:** Solve the equation (-4n)/6 - 17 = (4n)/2 - 17 for n.
```text
We need to solve the equation (-4n)/6 - 17.
First, we can think of each number next to the other. This means we are finding a common bottom number (denominator) for both n and 6. The common denominator is 6.
Next, the number 'n' is 6.
Then, the problem says we are finding the 'subtract' part, which is 17 minus 16. So, 17 - 16 = 1.
Now, our equation becomes 4n - 17 = 1.
Finally, to find 'n', we add 1 to both sides of the equation. So, 4n + 1 = 17.
Therefore, n = 17 - 17 = 0.
Answer: 0
```

### `g8_s1_20M` — `word_problem_multistep_linear`

#### `sealed_wp_01` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`10` (pos_int) | extracted=`10 months` | var_eq=True
**Question:** Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a $21 setup fee plus $9.90 per month with no discount. After how many months will both services have the exact same total cost?
```text
We need to find when both services will have the same total cost after many months.
First, let's find the difference in the cost after each month.
Streaming Service A charges $30 and then $12, so the difference is $30 - $12 = $18 each month.
Streaming Service B charges $9.90 and then $9.00, so the difference is $9.90 - $9 = $8.00 each month.
We want the difference to be exactly even so the rates stay the same. There are 2 months between them (February and August). So, we divide the monthly difference by 2 to find how many months: $8.00 ÷ 2 = $4.00. This is the starting difference amount.
Next, let's find the final cost after 10 months.
Streaming Service B: $8.00 ÷ 10 = $0.80 each month.
Streaming Service A: $4.00 ÷ 10 = $0.40 each month.
Now, we check if the monthly difference is $4.00. Yes, $4.00 is more than $30. So, Streaming Service A costs $4.00 more than Streaming Service B.
Let's check: Streaming Service A: $4.00 + $0.80 = $4.80. Streaming Service B: $30 + $0.40 = $3.40. They are the same!
Answer: 10 months
```

#### `sealed_wp_04` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`14` (pos_int) | extracted=`14` | var_eq=False
**Question:** Write and solve an equation. A photography studio charges an $80 sitting fee plus $16 per framed print, and offers a 25% educator discount on the whole bill. A second studio charges a $39 sitting fee plus $13.50 per framed print with no discount. How many framed prints make both studios cost the same?
```text
I will write a one-step equation.
First, we know that the studio charges $80 plus $16 per print which equals $106 total.
We know also that the second studio charges $39 plus $13.50 which equals $45.50 total.
So, we know that the total cost is $106 + $45.50 = $151.50 total, but we also know that the total cost of each unit is $106 + 13.50 = $121.50.
To find the number of 25% discounts on the total cost per framed print, we subtract the reduced total cost from the total cost per framed print: $151.50 - $121.50 = $31.50.
This means that we would need to get 31 framed prints to have the total cost of one framed print at $121.50.
We know that there are 11 framed prints cost $39 each. To find how many they would cost, we divide the total cost at one frame by 11: 154 ÷ 11 = 14.
Answer: 14
```

#### `sealed_wp_07` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`13` (pos_int) | extracted=`13` | var_eq=True
**Question:** Write and solve an equation. A triangle has side lengths (2x + 3) meters, (3x - 1) meters, and (x + 4) meters. A rectangle has length (3x + 2) meters and width (x + 5) meters. If the perimeter of the rectangle is 34 meters greater than the perimeter of the triangle, find the value of x.
```text
We need to find the value of 'x', which is the length of the rectangle.
First, let's add up the lengths of the sides of the triangle: 2x + 3 + 4 = 11.
Next, we know the perimeter of the triangle is 34 meters greater than the triangle's perimeter. So, 34 - 11 = 23 meters.
Then, this new shape has sides that are 23 meters long and 5 meters wide.
Now, we can write an equation that shows the perimeter (2x + 2) equals the area (23). So, 2x + 2 = 23. Then, 2x + 2 × 23 = 23 × 2 = 46.
Finally, we need to find what number 'x' makes the perimeter 46 minus 23. We can do 46 - 23 = 23. If we think of 23 as 10, then 46 - 10 = 36. So, 36 - 23 = 13.
Therefore, x = 13.
Answer: 13
```

#### `sealed_wp_10` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`11` (pos_int) | extracted=`11` | var_eq=True
**Question:** Write and solve an equation. Garden A is a rectangle measuring (2.5x + 3) meters by (x + 4) meters. Garden B is a rectangle measuring (1.5x + 12) meters by (x + 6) meters. Find the value of x that gives both gardens the same perimeter.
```text
We need to find the value of 'x', which is the outside perimeter of the rectangles.
First, let's find the perimeter for Garden A by adding its lengths and width: 2.5 + 3 + 4 = 10.5 meters.
Next, let's find the perimeter for Garden B by adding its lengths and width: 1.5 + 12 + 6 = 26 meters.
Now we know that Garden B has a perimeters of 26 and 26.
We are also given that Garden A has a perimeters of 10.5 and 10.5.
The difference between Garden A's perimeter and Garden B's perimeter is 10.5 - 10.5 = 0.5 meters.
Since both Area 2 and Area 3 (the perimeters of the rectangles) have a difference of 0.5 meters, this means one side of Garden B is 0.5 meters shorter than the other side.
Therefore, the perimeter of Garden B is the total perimeter minus the difference: 10.5 + 0.5 = 11 meters.
Answer: 11
```

#### `sealed_wp_13` (sealed_wp_offset_quantity) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`33` (pos_int) | extracted=`33` | var_eq=True
**Question:** Write and solve an equation. Shirt Vendor A charges a $34 screen fee plus $9 per shirt, and requires a club to purchase 3 extra staff shirts at the same rate. Vendor B charges a $141 screen fee plus $7 per shirt, and includes the first 2 shirts for free. How many club shirts (excluding staff shirts) must be ordered for the two quotes to match?
```text
Let's find the cost for each shirt without the staff shirts.
First, for Shirt Vendor A, the screen fee is $34 divided by $9. This is 3*9=27, so 27/9=29.
The extra staff shirt cost is $141/7, or $141/29=7/2, so 7/2=3.5. This totals $30+$1.5+$0.5 = $34.50 for the screen fee.
So far, the cost for 2 staff shirts is $34.50 + $27.5 = $61.25.
Next, for Vendor B, the screen fee is $34 divided by $7. This is 34 ÷ 7 = 4.5.
The first 2 shirts for free cost 3/2=1, so the cost for 2 shirts is $3.50+$1=3.50 = $4.50.
Now, let's find the cost for 3 extra staff shirts (including the $6 for the first 2). The extra cost is $67.50.
In total, these two reports add up: $61.25 + $4.50 = $65.75.
The total cost for 2 staff shirts is $65.75. To find how many shirts a club must order, we divide this total by 2: $65.75 ÷ 2=32.75.
Since 32 shirts is more than 2, we round up to the nearest whole number to get a pair of numbers that are good combinations.
Therefore, 33 shirts is a good choice because the 3/2 split is a $6.
Answer: 33
```

#### `sealed_wp_28` (sealed_wp_split_budget_or_mixture) — `strict_sampled_earliest_pass64` | strict `4/64` | gold=`40` (pos_int) | extracted=`40` | var_eq=True
**Question:** Write and solve an equation. A freight pallet holds 75 boxes in total: small boxes weigh 4 pounds each and large boxes weigh 11 pounds each. Including the 35-pound wooden pallet itself, the entire loaded pallet weighs 615 pounds. How many large boxes are on the pallet?
```text
We need to find how many large boxes are on the pallet.
First, let's find the total weight of all the boxes. We add the weight of the small boxes (4 pounds) and the large boxes (11 pounds): 4 + 11 = 15 pounds.
Next, we subtract this combined weight from the total weight of the pallet to find the weight of just the wooden pallet: 615 - 15 = 600 pounds.
Since each large box weighs 15 pounds and is on the pallet, there are 15 boxes for every 100 pounds of the pallet's weight.
So, we divide the total weight of the pallet by the weight of one large box: 600 ÷ 15 = 40.
Answer: 40
```

#### `sealed_wp_35` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `3/64` | gold=`12` (pos_int) | extracted=`12 weeks` | var_eq=False
**Question:** Write and solve an equation. Jar A starts with $160 and Maya removes $3 each week. Jar B starts with $20 and Maya adds $5 each week. After how many weeks will Jar B hold $18 more than half the amount remaining in Jar A?
```text
Answer: 12 weeks
```

#### `sealed_wp_38` (sealed_wp_consecutive_or_age_relation) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`25` (pos_int) | extracted=`25` | var_eq=True
**Question:** Write and solve an equation. Elena is currently 44 years old and her nephew is 8 years old. In how many years will Elena's age be 3 years more than twice her nephew's age at that time?
```text
First, let's find Elena's current age. Elena is 44 years old and her nephew is 8 years old. So, the nephew is 8 - 44 = 4 years old right now.
Next, let's find twice the nephew's age at that time. That is 2 × 4 = 8 years.
Then, Elena's age right now is her age as a fraction (44 as the denominator and 8 as the numerator). So, 44/8 years.
Now, we want to find twice her nephew's age at that time, which is 8 × 2 = 16 years.
The problem says Elena's age will be 3 years more than twice her nephew's age at that time. So, her nephew's age will be 16 + 3 = 19 years.
Finally, to find how many years later Elena will be 19, we subtract her age at that time from her age after: 44 - 19 = 25 years.
Answer: 25
```

## Checkpoint: `g8_s1_50M`

### `g8_s1_50M` — `symbolic_heldout`

#### `sealed_sym_35` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`-1` (neg_int) | extracted=`-1` | var_eq=True
**Question:** What value of m makes the equation 13 - (3m - 4(4m + 3)) = -3(m - 3) true?
```text
We need to find the value of m that makes the equation true.
The equation sounds like: 13 - (3m - 4(4m + 3)) = -3(m - 3)
First, we can simplify the part in the left hand column. We have 4 groups and 3 groups, so 4 divided by 3 is 1 with a remainder of 1. This means 4m - 1 = m.
Now the equation is 13 - (1m - 1) = -3(m - 3).
Next, we look at the right hand column. We have 3m and -3.
If we multiply 3m by 1m, we get 3m × 1m = 3m.
This means 3m = -3.
So, to find m, we need to divide 3m by -3.
Therefore, m = -3 / -3, which is -1.
Answer: -1
```

#### `sealed_sym_36` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `11/64` | gold=`1` (pos_int) | extracted=`1` | var_eq=True
**Question:** What value of n makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2) true?
```text
We need to find the value of n in the equation.
First, let's simplify the right side of the equation: 5n - 3(3n - 3) = 5n + 2.
Next, 5n - 3(3n) is the same as 5n - 30.
Then, 5n - 30 simplifies to 5n = 30.
So, the equation becomes 20 - 30 = 5(n + 2).
Now, we need to find what 5(n + 2) equals. We can do this by subtracting 5n from both sides of the equation.
5n + 2 = 5n + 2
5n + 2 = 10
So, 5n + 10 = 5n + 3.
Therefore, 5n = 15.
This means n = 15.
Finally, we need to find n. We can divide both 15 and 15 by 15. So, n = 15 / 15.
That gives us n = 1.
Answer: 1
```

#### `sealed_sym_43` (sealed_sym_neg_dist_extra) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`1/2` (pos_fraction) | extracted=`1/2` | var_eq=True
**Question:** Find the value of m in the equation 4(8 - 5m) + 6m = -2(3m - 9) + 10.
```text
We need to find the value of m in the equation.
First, let's solve the part inside the parentheses: 8 - 5m - 6m - 9 = -2(3m - 9).
Next, we do the opposite of multiplying, which is dividing. So, -2 × 9 ÷ 60 = -18.
Now the equation looks like this: -2 × 9 = -18.
To find m, we need to get rid of the 'm' on the right side. We do this by multiplying both sides by 9.
So, 2 × 9 = -18, which means 36 = -18.
Finally, to find m, we divide both sides by 36.
Therefore, m = -18 / 36.
We can simplify the fraction 18/36 by dividing both the top and bottom by 18. This gives 1/2.
Answer: 1/2
```

#### `sealed_sym_57` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `4/64` | gold=`4` (pos_int) | extracted=`4` | var_eq=True
**Question:** Find the value of k in the equation (3k)/6 + 6 = (-5k)/2 + 18.
```text
We need to find the value of k in the equation (3k/6 + 6) * (k/2 + 18).
First, let's simplify the part with k/2. Since k/2 is like 1/2 of 6, we get 1/2 * 6 = 3k.
Next, let's simplify the part with k. k is like 6. So, 3k + 6 = 6.
Then, we subtract 6 from both sides: 3k - 6 = 6.
Now, we add 6 to both sides: 3k = 6 + 6, which means 3k = 12.
Finally, to find k, we divide both sides by 3: k = 12 ÷ 3.
So, k = 4.
Answer: 4
```

#### `sealed_sym_59` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`0` (zero) | extracted=`0` | var_eq=False
**Question:** Solve the equation (-4n)/6 - 17 = (4n)/2 - 17 for n.
```text
We need to solve the equation (-4n)/6 - 17.
First, when n is 17, the equation becomes -17/6 - 17/6.
Next, we find a common bottom number for 6 and 6, which is 60.
Then, we change the fractions to have 60 on the bottom: -17/6 becomes -17/6, and 17/6 becomes 17.
Now, we subtract 17 from 17, which leaves 6.
So, the equation is -17/6 - 17/6 - 6.
Finally, we do the subtraction: -17/6 - 17/6 = 0.

Answer: 0
```

### `g8_s1_50M` — `word_problem_multistep_linear`

#### `sealed_wp_01` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `5/64` | gold=`10` (pos_int) | extracted=`10 months` | var_eq=True
**Question:** Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a $21 setup fee plus $9.90 per month with no discount. After how many months will both services have the exact same total cost?
```text
We need to find when both services will have the same total cost after many months.
First, let's find the difference in the cost after each service.
Streaming Service A charges $30, but Service B charges $9.90. So, Service B's cost goes down by $9.90 - $30 = $6.90 each month.
Next, let's find the total difference in their costs. Service A charges $30 and Service B charges $6.90, so Service A saves $30 - $6.90 = $24 each month.
Then, Service A saves $24 in total for 24 months, because 24 ÷ 24 = 1 each month.
Now, let's find Service B's total cost with a 20% discount. Service B charges $21, but Service A charges $30. So, Service B's total cost goes down by $21 - $30 = $9 each month.
Finally, we divide the total discount Service B paid by the monthly difference in costs: $9 ÷ $0.90 = 10. So, Service B will have $10 in savings, which means they will have the same total cost again.
Answer: 10 months
```

#### `sealed_wp_06` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`8` (pos_int) | extracted=`8 feet` | var_eq=True
**Question:** Write and solve an equation. A rectangular patio has a length of (4x - 3) feet and a width of (x + 7) feet. A square courtyard has a side length of (2x + 6) feet. For what value of x do the patio and the courtyard have the same perimeter?
```text
We need to find the value of 'x', which is a perimeter for the patio and courtyard.
First, let's find the value of the patio's length: 4 × (-4) feet = 4 × (-4) = 16 feet.
Next, let's find the value of the courtyard's width: 2 × ((2x + 6)) feet = 2 × (2x + 6) = 2 × 8 = 16 feet.
We know that the patio's length (16 feet) matches the side length (x + 6 feet). So, we can write: 16 = (2x + 6).
Then, to find what 'x' is, we can subtract 6 from both sides of the equation. 16 - 6 = x.
Now, to find 'x', we divide 16 by 2. So, x = 16 ÷ 2 = 8.
Answer: 8 feet
```

#### `sealed_wp_07` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`13` (pos_int) | extracted=`13` | var_eq=True
**Question:** Write and solve an equation. A triangle has side lengths (2x + 3) meters, (3x - 1) meters, and (x + 4) meters. A rectangle has length (3x + 2) meters and width (x + 5) meters. If the perimeter of the rectangle is 34 meters greater than the perimeter of the triangle, find the value of x.
```text
We are given the equation (x + 2) = 34 - 13 * 2, which represents the total perimeter of the rectangle.
First, we want to find the value of 'x', which stands for the length of the rectangle. We can take away 34 from both sides of the rectangle's equation: x = 34 - 13 * 2 - 1.
This simplifies the sides to x = 11 - 27.
Next, we need to find the length of the triangle and the rectangle. The triangle has sides of x + 3. The triangle's perimeter is 3x + 3, meaning 3x + 3 = 6x. The rectangle has a perimeter of 3 x (x + 5).
Since the rectangle has sides of x + 5, it is a square. The triangles are in corners (x + 5), and the rectangle is made up of x + 5 and x + 4, which makes 3x + 8.
So, we have two sides of the rectangle, (x + 5) = 34 - 13 x + 11 - 27.
Now, we can write this as 3x + 8 = 34 - 13x + 11, which simplifies to 3x + 14 = 34 - 13x + 11.
To make both sides equal, we can add 14 to both sides. This gives us 2x + 14 = 19.
Finally, we subtract 14 from both sides: 2x = 19 - 14.
This leaves us with x = 13.
Answer: 13
```

#### `sealed_wp_10` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`11` (pos_int) | extracted=`11 meters` | var_eq=True
**Question:** Write and solve an equation. Garden A is a rectangle measuring (2.5x + 3) meters by (x + 4) meters. Garden B is a rectangle measuring (1.5x + 12) meters by (x + 6) meters. Find the value of x that gives both gardens the same perimeter.
```text
We need to find the value of 'x' that makes both gardens have the same perimeter.
First, let's find the value of Garden A. Its sides are (2.5 + 3) and (1.5x + 12).
Next, we add the special parts: 2.5 + 12 = 15.
Then, we divide this sum by 2: 15 ÷ 2 = 7.5. So, Garden A equals 7.5 meters.
Now, let's find the value of Garden B. Its sides are (1.5x + 6) and (1.5x + 6).
We add the special parts: 1.5 + 6 = 8.
Then, we divide this sum by 2: 8 ÷ 2 = 4.
So, Garden B equals 4 meters.
Therefore, the value of x that gives both gardens the same perimeter is 7.5 meters + 4 meters = 11 meters.
Answer: 11 meters
```

#### `sealed_wp_13` (sealed_wp_offset_quantity) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`33` (pos_int) | extracted=`33` | var_eq=True
**Question:** Write and solve an equation. Shirt Vendor A charges a $34 screen fee plus $9 per shirt, and requires a club to purchase 3 extra staff shirts at the same rate. Vendor B charges a $141 screen fee plus $7 per shirt, and includes the first 2 shirts for free. How many club shirts (excluding staff shirts) must be ordered for the two quotes to match?
```text
We need to find how many club shirts to order for the two quotes if we use a special math rule.
First, for the quote with a $34 screen fee, each shirt costs $9. So, we divide $34 by $9 to find the cost per shirt: $34 ÷ $9 = 4 shirts.
Next, for the quote with $9 per shirt, each shirt costs $141. We divide $9 by $141 to find the cost for one shirt: $9 ÷ $141 = 9/13 shirts.
Then, we can find the cost for 4 shirts by dividing each cost by 9/13. So, 4 ÷ (9/13) = 4 × (13/9) = 54/9 shirts.
Now, for the quote with 5 shirts, each shirt costs $141. We divide $141 by 5 to find the cost per shirt: $141 ÷ 5 = $28 with $1 left over.
Since we need at least 2 shirts, we must add one more $28 shirt to get the 5-shirt discount. So, 5 + $28 = $33 shirts.
Answer: 33
```

#### `sealed_wp_19` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`15` (pos_int) | extracted=`15 days` | var_eq=True
**Question:** Write and solve an equation. Warehouse A starts with 520 crates and ships out 18 crates per day. Warehouse B starts with 290 crates and ships out 11 crates per day. After how many days will Warehouse A have twice as many crates remaining as Warehouse B?
```text
We need to find out after how many days Warehouse A will have less crates than Warehouse B.
First, let's find Warehouse B's crates. Warehouse A ships out 18 crates each day, and Warehouse B ships out 11 crates each day. So, Warehouse B has 18 - 11 = 7 more crates than Warehouse A each day.
Next, let's find Warehouse A's crates. Warehouse A ships out 520 crates each day, and Warehouse B ships out 290 crates each day. So, Warehouse A has 520 - 290 = 230 more crates than Warehouse B each day.
Then, we need to find a number that, when multiplied by itself, is both the number of crates in one day (520) and the number of crates in one day (230). The smallest number that fits both is 64.
Therefore, Warehouse A will have 64 crates after 15 days.
Answer: 15 days
```

#### `sealed_wp_23` (sealed_wp_angle_or_segment_sum) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`19` (pos_int) | extracted=`19` | var_eq=True
**Question:** Write and solve an equation. Two complementary angles (which sum to 90 degrees) measure 4(x - 3) degrees and (x + 7) degrees. Find the value of x.
```text
We need to find the value of x.
First, two complementary angles are two angles that add up to 90 degrees.
Next, we are given that one angle is 4 times x degrees, and the other angle is 7 times x degrees.
So, the sum of their values is (4 times x) + (7 times x), which means 4x + 7x = 90.
Then, we can take away 7 from both sides: 4x + 7x = 90 - 7x.
That gives us 5x - 7x = 90.
Now, to find what 5x is, we add 7 to both sides: 5x = 90 + 7.
This means 5x = 97.
Finally, to find x, we divide 97 by 5.
So, x = 19.
Answer: 19
```

#### `sealed_wp_25` (sealed_wp_angle_or_segment_sum) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`21` (pos_int) | extracted=`21` | var_eq=True
**Question:** Write and solve an equation. A 148-inch wooden beam is cut into three pieces with lengths 2(x + 7) inches, 3(x - 2) inches, and (x + 14) inches, with no wood wasted. Find the value of x.
```text
We need to find the value of 'x', which is the length of the third piece of a 148-inch beam.
First, let's find the value of the first piece by adding its lengths: 2 × (2 + 7) = 2 + 9 = 11.
Next, let's find the value of the second piece: 3 × (3 - 2) = 3 × 1 = 3.
Then, let's find the value of the third piece: 14 × (x - 14) = 14 × 10 - 4 = 54 - 4 = 50.
Now, we add all these values together to get the total value of the third piece: 11 + 3 + 50 = 63.
So, to find x, we divide this total value by 3: 63 ÷ 3 = 21.
Answer: 21
```

#### `sealed_wp_32` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`31` (pos_int) | extracted=`31` | var_eq=True
**Question:** Write and solve an equation. Crate A starts with 297 apples and workers remove 4 apples per minute. Crate B starts with 19 apples and workers add 2 apples per minute. After how many minutes will Crate A hold 11 more than twice the number of apples in Crate B?
```text
We need to find how many minutes it will take for both crates to have the same number of apples.
First, let's find the difference in apples between Crate A and Crate B at the start. Crate A has 297 and Crate B has 19. So, 297 - 19 = 288 apples. This difference stays the same as they work.
Next, let's look at the new change in crates. Crate B has 19 and Crate A has 288. So, 288 - 19 = 277 apples.
Now, let's see how the difference changes after the second amount of work. Crate B will have 277 apples and Crate A will have 288 apples. Crate A started with 19 and got 288. Adding 288 means it now has 297 - 288 = 9 more apples than Crate A.
Therefore, the number of extra apples Crate B gained from 19 to 297 is 9. We divide 297 by 9, which is 31 with a remainder of 1. So, it takes 31 minutes for Crate B to gain 9 extra apples.
Answer: 31
```

#### `sealed_wp_39` (sealed_wp_consecutive_or_age_relation) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`36` (pos_int) | extracted=`36` | var_eq=True
**Question:** Write and solve an equation. A baker packs cookies into three boxes. Box 2 holds 4 more cookies than twice the number in Box 1. Box 3 holds 3 times the result of subtracting 2 from the number in Box 1. Together all three boxes contain 214 cookies. How many cookies are in Box 1?
```text
We need to find out how many cookies are in Box 1.
First, let's figure out the total number of cookies in Box 1. Box 1 has 3 boxes, and each has 4 cookies. So, 3 × 4 = 12 cookies in Box 1.
Next, we know Box 2 has 4 more cookies than twice the number in Box 1. If we take away those extra 4 cookies from the total in Box 1, we have 12 - 4 = 8 cookies left.
Then, we figure out how many cookies are left in Box 2. Box 2 has 3 times the cookies in Box 1, so 3 × 8 = 24 cookies in Box 2.
Now, we add the cookies that are left in Box 1 and Box 2: 8 + 24 = 32 cookies.
Finally, this total of 32 cookies matches the total given in the problem. So, 12 (Box 1) + 24 (Box 2) = 36 cookies.
Answer: 36
```

#### `sealed_wp_40` (sealed_wp_consecutive_or_age_relation) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`50` (pos_int) | extracted=`50` | var_eq=True
**Question:** Write and solve an equation. Two research teams split a grant. Team A's share is 3(x - 5) thousand dollars and Team B's share is 2(x + 9) thousand dollars. If Team A receives 17 thousand dollars more than Team B, find the value of x.
```text
We need to find the value of x, which is the number Team A gets.
Team A's share is (3*x - 5) thousand dollars.
Team B's share is (2*x + 9) thousand dollars.
Team A received 17 thousand dollars more than Team B.
So, we add 17 thousand dollars to Team A's share: 3(x - 5) + 17 thousand.
This means we have 48(x - 5) + 17 thousand.
Combining the 'x' terms, 48(x - 5) equals 48(x + 9), which simplifies to 48(x + 9) + 48(x - 5) = 9x + 48.
Now, combine like terms: 9x + 48 = 48.
Subtract 48 from both sides: 9x = 42.
Divide by 9: 9x = 5.
Multiply by 10: x = 5 x = 50.
Answer: 50
```

## Checkpoint: `g8_s1_100M`

### `g8_s1_100M` — `symbolic_heldout`

#### `sealed_sym_33` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`-2` (neg_int) | extracted=`-2` | var_eq=True
**Question:** Solve for n: 8 - (2n - 3(3n - 3)) = 3(n - 3)
```text
We need to find the value of n in the equation 8 - (2n - 3(3n - 3)) = 3(n - 3).
First, let's simplify the part with the terms inside the parentheses. We can divide both sides of 8 - 3 by 2.
On the left side, 8 - 3 = 5.
Then, we divide 5 by 2 to get 2. So, both sides become 2n.
Now the equation is 2n - 2 = 3(n - 3).
Next, we need to find what number n is "minus 3" from 2n. We can do this by subtracting 3 from 2n.
So, 2n - 3 = 2n.
When you subtract a number from itself, you get -2. This means n = -2.
Answer: -2
```

#### `sealed_sym_35` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`-1` (neg_int) | extracted=`-1` | var_eq=True
**Question:** What value of m makes the equation 13 - (3m - 4(4m + 3)) = -3(m - 3) true?
```text
We need to find the value of m that makes the equation true.
First, let's put together the "times" parts: 3m - 4m - 3(4m).
This simplifies to 3m - 4m = -3.
Next, we have 3m - 3 on one side and 4m - 3 on the other side. So we have -2m - 4m - 3.
Then, we subtract the numbers on the left side: 3m - 4 = -1.
Now, we subtract the numbers on the right side: 4m - 3 = -1.
Therefore, m = -1.
Answer: -1
```

#### `sealed_sym_36` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `16/64` | gold=`1` (pos_int) | extracted=`n=1` | var_eq=True
**Question:** What value of n makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2) true?
```text
We need to find the value of n that makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2).
First, let's put "5n" and "n + 2" together. We know that "n + 2" means we take away 2.
So, 5n + 2 = 5(n).
Next, our equation is now 20 - 5n = 5(n + 2).
Then, we need to take away 5n from both sides of the equal sign. So, 20 - 5n = 5(n + 2).
This means 20 - 5n = 5n + 2.
Now, if we take away 5n from both sides, we get 2n = 1.
Therefore, n = 1.
Answer: n=1
```

#### `sealed_sym_43` (sealed_sym_neg_dist_extra) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`1/2` (pos_fraction) | extracted=`1/2` | var_eq=True
**Question:** Find the value of m in the equation 4(8 - 5m) + 6m = -2(3m - 9) + 10.
```text
We need to solve the equation 4(8 - 5m) + 6m = -2(3m - 9) + 10.
First, let's simplify the equation by replacing 'm' with 2. So 4(8 - 5m) + 6m = 2m + 2m + 10 becomes 4(2m - 8m) + 2m + 10 = 2m + 10.
Next, combine like terms: 2m + 2m + 10 = 12m.
Now the equation is 12m = 2m + 10.
To find 'm', we subtract 10 from both sides: 12m - 10 = 2m.
This means 2m = 2.
Then, to find 'm', we divide both sides by 2: 2m = 1.
Therefore, m = 1/2.
Answer: 1/2
```

#### `sealed_sym_54` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`-6` (neg_int) | extracted=`-6` | var_eq=True
**Question:** What value of y makes the equation (-4y)/3 - 17 = (-4y)/4 - 15 true?
```text
We need to find the value of y in the equation (-4y)/3 - 17 = (-4y)/4 - 15.
First, let's simplify the equation. We have 4 - 15 on one side and 3 - 17 on the other side.
To get to the final side, we need to find what number to take away from 15, going down 15 steps.
Going down 15 steps from 4 (from 4y)/3 is 3 (because 4 - 3 = 1).
Going down 15 - 15 = 0 makes the equation simpler.
Now our equation is 3 - 0 = 3.
Next, we need to find what number 3 takes away from 3 to make it - 3.
We can find this by subtracting 3 from 3.
So, -3 - 3 = -6.
Answer: -6
```

#### `sealed_sym_57` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`4` (pos_int) | extracted=`4` | var_eq=True
**Question:** Find the value of k in the equation (3k)/6 + 6 = (-5k)/2 + 18.
```text
We need to solve the equation (3k/6 + 6) / (6 + 2) = (-5k/2 + 18).
First, let's add the numbers on the left side: 6 + 2 + k = 13.
Now the equation looks like this: 3k = 13.
Next, we want to find k, which means how many times 3k goes into 13.
We can divide 13 by 3.
So, 13 ÷ 3 = 4.
Answer: 4
```

#### `sealed_sym_59` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`0` (zero) | extracted=`n = 0` | var_eq=True
**Question:** Solve the equation (-4n)/6 - 17 = (4n)/2 - 17 for n.
```text
We need to find the value of n in the equation (-4n)/6 - 17 = (4n)/2 - 17.
First, let's simplify the part with n on both sides.
(4n) divided by (6 - 17) equals 0.
So, the equation becomes (4n - 17)/6 = N.
Next, we have 4n - 17, which means 17 - 17.
Now, we want to find what 17 minus 17 equals.
We can think: "What number added to 17 makes 17?"
So, 17 - 17 = 0.
Therefore, n = 0.
Answer: n = 0
```

### `g8_s1_100M` — `word_problem_multistep_linear`

#### `sealed_wp_01` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `5/64` | gold=`10` (pos_int) | extracted=`10 months` | var_eq=True
**Question:** Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a $21 setup fee plus $9.90 per month with no discount. After how many months will both services have the exact same total cost?
```text
We need to find when both services will have the same total cost after many months.
First, let's find the starting discount amount. Streaming Service A adds $12, and Streaming Service B adds $9.90. So, the starting discount is $12 - $9.90 = $3. Studying this helps us see that both services save $3 each month.
Next, let's look at the difference in the starting discount. Streaming Service A saves $3 per month, and Streaming Service B saves $9 per month. So, the $3 monthly discount from Streaming Service A is worth (3 × $3) - $9 = $2. This means after 1 month, both services will have $2 more total than they would on the first month.
Then, let's look at the total for both services after 1 month. Streaming Service A charges $30, and Streaming Service B charges $21. So, the total for both services after 1 month is $30 + $21 = $51.
Finally, we want to know when both services have the same total cost. We divide the total after 1 month by the amount earned each month: $51 ÷ $5 = 10. This means after 10 months, both services will have the same total cost.
Answer: 10 months
```

#### `sealed_wp_04` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`14` (pos_int) | extracted=`14` | var_eq=True
**Question:** Write and solve an equation. A photography studio charges an $80 sitting fee plus $16 per framed print, and offers a 25% educator discount on the whole bill. A second studio charges a $39 sitting fee plus $13.50 per framed print with no discount. How many framed prints make both studios cost the same?
```text
We want to find how many framed prints make the studio charges the same.
First, let's use the first studio. It charges $80 and has an $80 sitting fee. So, the cost for the first studio is $80 + $16 = $96.
Next, let's use the second studio. It charges $39 and has a $13.50 discount. So, the cost for the second studio is $39 + $13.50 = $52.50.
Then, we compare the costs: $96 (first studio) is more than $52.50 (second studio).
Now, the studio charges $80 less per framed print than if they were the same price. So, we subtract $80 - $96 = $14.
Therefore, 14 framed prints make the studio charges the same.
Answer: 14
```

#### `sealed_wp_06` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `6/64` | gold=`8` (pos_int) | extracted=`8 feet` | var_eq=True
**Question:** Write and solve an equation. A rectangular patio has a length of (4x - 3) feet and a width of (x + 7) feet. A square courtyard has a side length of (2x + 6) feet. For what value of x do the patio and the courtyard have the same perimeter?
```text
We need to find the value of 'x', which is the outside edge of the rectangular patio.
First, let's calculate the length of the rectangular patio. The problem tells us its area is 4 × (4 - 3).
We can think of 4 × (4 - 3) as 4 × (4 - 2).
So, the patio's length is 4 × (4 - 3) feet, which equals 12 feet.
Next, let's calculate the width of the square courtyard. The problem tells us its area is 2 × (2 + 6).
So, the square courtyard's width is 2 × (2 + 6) feet, which equals 4 feet.
Therefore, the perimeter of the patio is 12 feet + 12 feet + 4 feet = 24 feet.
Now, we want to find the value of 'x', which is the outside edge of the rectangular patio.
The perimeter of a rectangle is found by adding all four sides: 2 times (length + width).
So, we add the patio's length and width: 12 feet + 4 feet = 16 feet.
Finally, we divide by 2 to find x: 16 ÷ 2 = 8 feet.
Answer: 8 feet
```

#### `sealed_wp_10` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`11` (pos_int) | extracted=`11` | var_eq=True
**Question:** Write and solve an equation. Garden A is a rectangle measuring (2.5x + 3) meters by (x + 4) meters. Garden B is a rectangle measuring (1.5x + 12) meters by (x + 6) meters. Find the value of x that gives both gardens the same perimeter.
```text
We need to find the value of 'x' that makes both gardens have the same perimeter, which means covers the area 'x' square meters.
First, let's find the area of Garden A. It is (2.5x + 3) meters long and 1.5 meters wide. So, its area is 2.5 × (1.5) = 4 square meters.
Next, let's find the area of Garden B. It is (1.5x + 12) meters long and 6 meters wide. So, its area is 1.5 × (6) + 12 = 7.5 × 6 = 42 square meters.
Now, we compare the areas: Garden A has a perimeter of 4 + 42 = 46 meters. Garden B has a perimeter of 42 + 6 = 48 meters.
For the same area (garden A+ garden B), the sum of its perimeters is the same as the sum of its areas. So, we write it as (2.5x + 48) / 2 = 46 / 2 = 22.
Therefore, we want to find 'x', which is half of (2.5x + 22). So, we divide 22 by 2, which gives 22 ÷ 2 = 11.
Answer: 11
```

#### `sealed_wp_12` (sealed_wp_offset_quantity) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`28` (pos_int) | extracted=`28` | var_eq=True
**Question:** Write and solve an equation. Bakery A charges a $12 delivery fee plus $3.50 per cupcake, and requires ordering 6 extra sample cupcakes at the same price. Bakery B charges a $65 delivery fee plus $2.75 per cupcake, with 4 complimentary cupcakes subtracted from the billed count. For how many event cupcakes (excluding samples) do both bakeries cost the same?
```text
We need to find the total number of event cupcakes without any free samples.
First, let's find Delivery Fee + $12.
That gives a total of 12 + $12 = $24.
Next, let's find Cupcakes Per Dollar.
 bakery A charges a $12 fee, so 24 ÷ $12 = 2 cupcakes per dollar.
bakery B charges a $65 fee, so 24 ÷ $65 = 2 cupcakes per dollar.
For 4 free cupcakes, they need 2 * 4 = 8.
Now, we add the cost of the sample cupcakes and the total for free cupcakes: $24 + $8 = $32.
Then, we subtract the free cupcakes from the total delivery fee: 32 - 4 = 28.
Therefore, 28 event cupcakes cost the same as 28 cupcakes without any free samples.
Answer: 28
```

#### `sealed_wp_14` (sealed_wp_offset_quantity) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`22` (pos_int) | extracted=`22` | var_eq=True
**Question:** Write and solve an equation. Cloud Host A charges a $25 account fee plus $4 per compute hour, and bills for 5 mandatory configuration hours at the same hourly rate. Cloud Host B charges an $88 account fee plus $2.50 per compute hour, and credits 4 free trial hours against the billed hours. For how many active compute hours (excluding configuration hours) do both hosts cost the same?
```text
We want to find out for how many hours Cloud Host A and Cloud Host B both charge, and if they cost the same.
First, let's think about the cost for one trial hour. Cloud Host A charges $4 for every 1 hour, and Cloud Host B charges $88 for every 1 hour.
Next, we can try to see if a certain number of "court" hours works. If we divide the total cost ($88) by the daily charge ($4) for one trial hour, we find that $88 ÷ $4 = 22. This means 22 trial hours would cost $22.
Now, let's divide the daily charge ($88) by the court hours (22) to see how many court hours are in one day. $88 ÷ 22 = 4 with 4 "court" hours left over.
So, the daily charge is $88 ÷ 22 = $4. And the court hours are $22 ÷ 22 = 1.
This means that for every 1 court hour, Cloud Host A charges $4 - $1 = $3. And for every 1 court hour, Cloud Host B charges $88 - $1 = $87.
Therefore, both hosts charge the same amount for 22 trial hours, which matches our finding.
Answer: 22
```

#### `sealed_wp_16` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`18` (pos_int) | extracted=`18 weeks` | var_eq=True
**Question:** Write and solve an equation. Savings Account A starts with $110 and receives $14 every week. Savings Account B starts with $37 and receives $8 every week. After how many weeks will Account A's balance be exactly twice Account B's balance?
```text
We need to find out after how many weeks both Savings Account A and Savings Account B will have the same balance.
First, let's find the difference in how much each Account handles. Savings Account A handles $14 each week, and Savings Account B handles $37 each week. So, $14 - $37 = $7 more per week for Savings Account A.
Next, we need to know how many weeks it takes for Savings Account A to pay off $110. We divide the total starting money by the extra cost each week: $110 ÷ $7 = 15 weeks.
Then, let's find out how much Account B takes overall. Savings Account B handles $8 each week, and Savings Account A handles $37 each week. So, $8 + $37 = $55 each week.
Now, we want to know how long it takes for both Account A and Account B to have the same balance. We divide the total difference by how much each Account handles: $110 ÷ $55 = 18 weeks.
Answer: 18 weeks
```

#### `sealed_wp_18` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`17` (pos_int) | extracted=`17 days` | var_eq=True
**Question:** Write and solve an equation. Runner A has already logged 48 miles this season and runs 6 miles each day. Runner B has logged 15 miles and runs 4 miles each day. After how many days will twice Runner B's total mileage equal Runner A's total mileage plus 16 miles?
```text
We need to find out after how many days Runner B will catch up to Runner A.
First, let's find out how much more distance Runner B needs to catch up. That is 48 miles - 15 miles = 33 miles.
Next, Runner B runs 4 miles each day. So, it will take Runner B 33 miles ÷ 4 miles per day = 8 days to make up the 33 miles.
Then, Runner B starts with twice Runner A's total mileage. In 8 days, Runner B will have 2 × 8 = 16 miles.
Now, Runner B needs to make up the difference of 33 miles - 16 miles = 17 miles.
Since Runner B runs 4 miles each day, it will take 17 days to make up 17 miles.
Answer: 17 days
```

#### `sealed_wp_23` (sealed_wp_angle_or_segment_sum) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`19` (pos_int) | extracted=`19 degrees` | var_eq=True
**Question:** Write and solve an equation. Two complementary angles (which sum to 90 degrees) measure 4(x - 3) degrees and (x + 7) degrees. Find the value of x.
```text
We need to find the value of x.
First, the two angles are 4(x - 3) and 4(x + 7).
Next, we figure out "x" by taking away 3x and 7 from both sides of the angle. So, 4x - 3x = 4x + 7.
Then, we combine the x terms: 4(x - 3) + 4(x + 7).
This simplifies to 4x + 11.
Now, we set this equal to 90 degrees.
So, 4x + 11 = 90.
To find what 4x is, we subtract 11 from 90: 90 - 11 = 79.
Therefore, 4x = 79.
Finally, to find x, we divide 79 by 4: x = 19 degrees.
Answer: 19 degrees
```

#### `sealed_wp_35` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`12` (pos_int) | extracted=`12 weeks` | var_eq=True
**Question:** Write and solve an equation. Jar A starts with $160 and Maya removes $3 each week. Jar B starts with $20 and Maya adds $5 each week. After how many weeks will Jar B hold $18 more than half the amount remaining in Jar A?
```text
We need to find out after how many weeks Jar B will have half the amount of money left.
First, let's find the difference in money between Jar A and Jar B at the end. Jar B starts with $20 and Jar A starts with $160, so the difference is $20 - $160 = $40.
Next, we need to find out how much money was removed from Jar B. Jar B started with $160 and then added $5 each week, so it removed $160 - $5 = $155 from Jar B.
Then, we need to find out how much money is remaining in Jar A after the money is taken out. Jar A started with $160 and had half of that money left. So, it had $160 - $155 = $15.
Now, we find how many weeks it will take for Jar B to have $18 more than half the money remaining. We divide the remaining money by the difference in money left: $180 ÷ $15 = 12.
Therefore, it will take 12 weeks for Jar B to hold half the money remaining in Jar A.
Answer: 12 weeks
```

## Checkpoint: `k5_20M`

### `k5_20M` — `symbolic_heldout`

#### `sealed_sym_13` (sealed_sym_frac_dist) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`8/3` (pos_fraction) | extracted=`24/9` | var_eq=True
**Question:** Find the value of x in the equation (2/3)(6x - 3) + 3x = (2/3)(6x + 9).
```text
We need to find the value of x in the equation (2/3)(6x - 3) + 3x = (2/3)(6x + 9).
First, we look at the parts with x: 2/3 and 6x. To add them, we find a common bottom number, which is 36.
So, 2/3 becomes 24/36 (because 2 × 12 = 24 and 3 × 12 = 36). And 6x becomes 36/3.
Now the equation is 24/3 + 3x = (2/3)(6x + 9).
Next, we figure out what 2/3 of the difference (between 3x and 6x) is. We reduce both fractions to 2/3.
Then, we subtract 2/3 from both sides to find where 3x is: 6x - 2/3 = 5x - 2/3.
That gives us 3x = 3/3.
Now, we divide both sides by 3 to find x: x = 1/3.
So, 24/3 + 3x = 2x.
To find 2x, we multiply 24/3 by 1/3: 24/3 × 1/3 = 24/9.
Answer: 24/9
```

#### `sealed_sym_33` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`-2` (neg_int) | extracted=`-2` | var_eq=True
**Question:** Solve for n: 8 - (2n - 3(3n - 3)) = 3(n - 3)
```text
We need to find the value of n in the equation 8 - (2n - 3(3n - 3)) = 3(n - 3).
First, let's simplify the parts with the 'n' terms. 2n - 3(3n - 3) is the same as 2n - 3.
Next, we have 8 minus n, which we write as -8.
Then, our equation becomes 8 - n - 3.
Now, we work from left to right. We need to subtract 8 and minus 3. Imagine you are at -8 on a number line and you are subtracting 3.
If you subtract 3 from 8, you get 5.
So, you start at 8 and go back 3 steps to -3.
Therefore, 8 - 3 = -2.
Answer: -2
```

#### `sealed_sym_35` (sealed_sym_nested_parens) — `strict_greedy_pass1` | strict `1/64` | gold=`-1` (neg_int) | extracted=`-1` | var_eq=True
**Question:** What value of m makes the equation 13 - (3m - 4(4m + 3)) = -3(m - 3) true?
```text
We need to find the value of m that makes the equation true.
First, let's put together the parts that are the same: 3m and 4m are the same length.
So, the equation becomes 13 - (3m - 4(4m + 3)) = -3(m - 3).
Next, we need to find what number 3m and 4m are, and then subtract 3 from both sides of the equation.
That gives us 13 - (3m - 4).
Then, we subtract 3 from both sides: 13 - 3 = 10.
Now the equation is 10 - 4 = -3.
To find m, we need to figure out what number, when you take away 4, leaves you with just 0.
So, m = -3 - 4, which is -1.
Answer: -1
```

#### `sealed_sym_36` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `6/64` | gold=`1` (pos_int) | extracted=`1` | var_eq=True
**Question:** What value of n makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2) true?
```text
We need to find the value of n that makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2).
First, let's put the "n" terms together: 5n - 3(3n - 3) = 5n + 2.
That means 5n - 6n = 2n + 2.
Next, we add 2 to both sides: 5n = 8n + 2.
Then, we take the absolute value of n and subtract 6: 5n = 8.
Finally, we divide both sides by 8: n = 1.
Answer: 1
```

#### `sealed_sym_50` (sealed_sym_neg_dist_extra) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`-6` (neg_int) | extracted=`-6` | var_eq=True
**Question:** Solve the equation 3(-7 - 6m) + 2m = -3(4m - 2) - 3 for m.
```text
We need to find the value of m for the equation.
First, we copy the sign: 3(-7 - 6m) + 2m = -3(4m - 2).
Next, we put 3 back on both sides: -3(4m - 2) = -3(2m).
Then, we multiply by -3 and add 2: (-3 × 2) - 3 × 2. We do multiplication and addition twice. (2 × 2) - 3 × 2 = -6.
So, the problem becomes 3(-3 × 2) + 2(-3 × 2).
Now, we use multiplication again: -3 × 2 = -6.
Since -3 and -6 have the same number, they are equal: 3(-3 × 2) = -6.
Therefore, m = -6.
Answer: -6
```

#### `sealed_sym_57` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`4` (pos_int) | extracted=`4` | var_eq=True
**Question:** Find the value of k in the equation (3k)/6 + 6 = (-5k)/2 + 18.
```text
We need to find the value of k in the equation (3k/6+6=-5k/2+18) and then add it to the result of (-5k/2+18).
First, let's add all the parts inside the parentheses: (3k - 6) + (6 + 18) = 23.
Next, we take the total value, which is 23, and subtract it from 3k.
So, 3k - 23 = -17.
Then, we add 18 to this result: -17 + 18 = 4.
Answer: 4
```

#### `sealed_sym_59` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `4/64` | gold=`0` (zero) | extracted=`0` | var_eq=False
**Question:** Solve the equation (-4n)/6 - 17 = (4n)/2 - 17 for n.
```text
We need to solve the equation (-4n)/6 - 17.
First, we can remove the parentheses because we know that 17 = n.
Next, we put the numbers in order: -4n - 17.
Then, we add the numbers from left to right.
There are 17, so -4n becomes -17.
Now, we add 17 + 17 = 34.
Finally, we subtract 34 from 37.
So, -4n - 17 = 34 - 34 = 0.
Answer: 0
```

### `k5_20M` — `word_problem_multistep_linear`

#### `sealed_wp_01` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`10` (pos_int) | extracted=`10 months` | var_eq=True
**Question:** Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a $21 setup fee plus $9.90 per month with no discount. After how many months will both services have the exact same total cost?
```text
We need to find when both services will have the same total cost after many months.
First, let's find the difference in the total fee. Streaming Service A costs $30, and Streaming Service B only charges $9.90. So, $30 - $9.90 = $21.
Next, we see how much Streaming Service A saves in one month by comparing their starting fees. Streaming Service A pays $21 upfront, and then it pays $12 each month. So, $21 ÷ $12 = $1.50 each month. Streaming Service B pays $9.90 and then it pays $10.00 each month. So, Streaming Service B pays $9.90 - $10.00 = $8.90 each month.
Now, we will see how many months it takes for both services to pay the same total amount after 10 months.
After 10 months, both services will pay $8.90 per month.
So, 10 months will pass and they will pay the same.
Answer: 10 months
```

#### `sealed_wp_04` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`14` (pos_int) | extracted=`14` | var_eq=True
**Question:** Write and solve an equation. A photography studio charges an $80 sitting fee plus $16 per framed print, and offers a 25% educator discount on the whole bill. A second studio charges a $39 sitting fee plus $13.50 per framed print with no discount. How many framed prints make both studios cost the same?
```text
We want to find how many framed prints make both studios cost the same.
First, let's use the first studio. It charges $80 and has an $80 sitting fee. So, the other studio charges $80 - $80 = $20.
Next, the first studio charges $16 per printed frame with no discount. This means it spends $16 on printing and gives $16 to the other studio for processing. So, the first studio makes $16 - $16 = $0.
Now, let's look at the second studio. It charges $39 and has a 25% discount. A 25% discount means it charges half the price.
Since $39 is half of $39, the second studio will cost half the price of the first studio. Half of $16 is $16 ÷ 2 = $8.
Therefore, the second studio would cost $39 - $8 = $29.
Since both studios cost the same, we need to divide the $29 by 2. So, $29 ÷ 2 = $14 with a remainder of 1.
This means they cost the same.
Answer: 14
```

#### `sealed_wp_06` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`8` (pos_int) | extracted=`8 feet` | var_eq=True
**Question:** Write and solve an equation. A rectangular patio has a length of (4x - 3) feet and a width of (x + 7) feet. A square courtyard has a side length of (2x + 6) feet. For what value of x do the patio and the courtyard have the same perimeter?
```text
We need to find 'x', which is the value of 'x' where 'x' is the side length of the patio.
First, let's find the value of the side length of the square courtyard. The side of the square courtyard is (2x + 6) feet, and the number outside the square tells us the side length.
So, we add the side length and the square side: 2x + 6 = 8x.
Next, the perimeter of a square is found by adding all four sides, or 4 times one side length. So, the perimeter of the square courtyard is 4 × 8 = 32 feet.
Then, we know the patio's length (4x) and the courtyard's side (2x + 6) both have the same perimeter.
Therefore, we can set them equal to each other: 4x = 32.
Now, to find 'x', we divide 32 by 4. So, x = 32 ÷ 4 = 8.
Answer: 8 feet
```

#### `sealed_wp_07` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`13` (pos_int) | extracted=`13 meters` | var_eq=True
**Question:** Write and solve an equation. A triangle has side lengths (2x + 3) meters, (3x - 1) meters, and (x + 4) meters. A rectangle has length (3x + 2) meters and width (x + 5) meters. If the perimeter of the rectangle is 34 meters greater than the perimeter of the triangle, find the value of x.
```text
We need to find the length of the rectangle, which has a length of 34 more than the triangle's side, and a width of 5 more than the triangle's width. The perimeter of the rectangle is 34 + 3x + 5(3x + 2) = 34 + 11x + 25 = 34 + 25 = 69 meters. The problem tells us the answer to the first part of the equation is 69.
Now, let's check the second part of the equation:
The perimeter of the rectangle is 69 + 3x + 5(3x + 2) = 69 + 3x + 10 + 5(5x + 5) = 69 + 20 + 10 = 99 meters. This matches the given perimeter.
Then, we can find the value of x. The rectangle's width (5x + 5) is 5x + 5 = 3x + 10. Since 3x + 10 = 13, x is 13.
The first part of the equation gives us 34 + 69 = 99, which equals 100 meters. This also matches the given perimeter.
Therefore, x = 13 meters.
Answer: 13 meters
```

#### `sealed_wp_16` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`18` (pos_int) | extracted=`18 weeks` | var_eq=True
**Question:** Write and solve an equation. Savings Account A starts with $110 and receives $14 every week. Savings Account B starts with $37 and receives $8 every week. After how many weeks will Account A's balance be exactly twice Account B's balance?
```text
We need to find out after how many weeks both accounts will have the same balance.
First, let's see how much Balance A earns each week. It starts with $110 and gets $14 for income, so $110 - $14 = $96 each week.
Next, let's see how much Balance B earns each week. It starts with $37 and gets $8 for income, so $37 - $8 = $31 each week.
Then, we want both accounts to have $96 + $31 = $127.
Now, we check if the balances are exactly the same. Both balances are $127, so no matter how many weeks pass, they are the same.
Answer: 18 weeks
```

#### `sealed_wp_18` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`17` (pos_int) | extracted=`17` | var_eq=True
**Question:** Write and solve an equation. Runner A has already logged 48 miles this season and runs 6 miles each day. Runner B has logged 15 miles and runs 4 miles each day. After how many days will twice Runner B's total mileage equal Runner A's total mileage plus 16 miles?
```text
We need to find out after how many days for twice Runner B's total mileage to be the same as Runner A's total mileage.
First, let's figure out how much more Runner B's total mileage than Runner A's first 48 miles needs. Runner B has already run 15 miles, so we subtract that from the total needed: 48 - 15 = 33 miles.
Next, Runner B has run 15 miles out of the total needed for twice Runner B's total mileage. So, Runner B's total mileage is 15 miles out of 48 miles.
Then, we set up an equation to find twice Runner B's total mileage: 48 - 15 + 16.
Now, let's calculate: 48 - 15 = 33.
So, 33 - 16 = 17.
Therefore, twice Runner B's total mileage equals Runner A's total mileage plus 17 miles.
Answer: 17
```

#### `sealed_wp_32` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`31` (pos_int) | extracted=`31 minutes` | var_eq=True
**Question:** Write and solve an equation. Crate A starts with 297 apples and workers remove 4 apples per minute. Crate B starts with 19 apples and workers add 2 apples per minute. After how many minutes will Crate A hold 11 more than twice the number of apples in Crate B?
```text
We need to find out how many minutes Crate A will hold 11 apples.
First, let's find the number of apples in Crate A. Crate A starts with 297 apples and removes 4 apples each minute. So, in 297 ÷ 4 = 74 apples, Crate A holds 74 × 4 = 294 apples.
Next, let's find the number of apples in Crate B. Crate B starts with 19 apples and adds 2 apples per minute. So, in 19 + 2 = 21 apples, Crate B holds 21 × 2 = 42 apples.
Now, we want to know when Crate A holds 11 apples. Since 42 is more than 11, Crate A will hold 42 - 11 = 31 apples.
Answer: 31 minutes
```

#### `sealed_wp_35` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `3/64` | gold=`12` (pos_int) | extracted=`12 weeks` | var_eq=True
**Question:** Write and solve an equation. Jar A starts with $160 and Maya removes $3 each week. Jar B starts with $20 and Maya adds $5 each week. After how many weeks will Jar B hold $18 more than half the amount remaining in Jar A?
```text
We need to find out after how many weeks Jar B will have half the amount of money in Jar A.
First, let's see how much money is left in Jar A after Jar B takes out $3 each week. Jar A has $160 - $3 = $157 left.
Next, Maya adds $5 each week. So, Maya adds $5 × $3 = $15 each week. This means Maya adds $15 to cover the $160 that Jar B took out.
Now, we can find out how much more money Jar B needs to have (half the money in Jar A) to reach a total of $180. We divide the money left by the money needed: $180 ÷ $15 = $12.
So, Jar B needs $12 more than the amount remaining in Jar A.
Answer: 12 weeks
```

## Checkpoint: `k5_50M`

### `k5_50M` — `symbolic_heldout`

#### `sealed_sym_13` (sealed_sym_frac_dist) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`8/3` (pos_fraction) | extracted=`24/9` | var_eq=True
**Question:** Find the value of x in the equation (2/3)(6x - 3) + 3x = (2/3)(6x + 9).
```text
We need to find the value of x in the equation (2/3)(6x - 3) + 3x = (2/3)(6x + 9).
First, we combine like terms: 2/3 * x = 6x - 3.
Next, we multiply the fractions across the equal sign. This gives us 2/3 * x = (6/3)x.
Then, we need to solve the equation. This means we have 2/3 * x = (6/3)x + 6x.
Now, when we have the same bottom number for all the parts, we add the fractions: 2/3 + 6/3 = 8/3.
So, the equation becomes 8/3 + 6x = (6/3)x + 3x.
If we take away 6x from both sides, we are left with 8/3 + 3x = (3/3)x.
Finally, to find x, we first multiply both sides by 3 to get rid of the fractions: 8 × 3 = 24 and 3 × 3 = 9.
Therefore, x = 24/9.
Answer: 24/9
```

#### `sealed_sym_35` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`-1` (neg_int) | extracted=`-1` | var_eq=True
**Question:** What value of m makes the equation 13 - (3m - 4(4m + 3)) = -3(m - 3) true?
```text
We need to find the value of m that makes the equation true.
First, we look at the part of the equation that does not have a 'm' in it. That is (3m - 4) minus 3.
Next, this means we need to solve 3m - 4 - 3.
Then, we subtract 4 from both sides of the equation. So, 3m - 4 = -3.
Now, if you have 3m and you take away 3 from both sides, you are left with 3m = -1.
So, m = -1.
Answer: -1
```

#### `sealed_sym_36` (sealed_sym_nested_parens) — `strict_sampled_earliest_pass64` | strict `5/64` | gold=`1` (pos_int) | extracted=`1` | var_eq=True
**Question:** What value of n makes the equation 20 - (5n - 3(3n - 3)) = 5(n + 2) true?
```text
We need to find the value of n in the equation.
The problem gives us the equation 20 - (5n - 3(3n - 3)) = 5(n + 2).
First, we simplify 5n by taking away 3n, which leaves 2n.
Next, we subtract 3n from both sides of the equation. This leaves 2n - 3n = 2, with n being the number we subtracted.
So, both sides of the equation become 2n = 2.
Then, we divide both sides by 2. This gives us 2n = 0.5.
Now, we find the value of n by multiplying both sides by 2. So, n = 0.5 × 2 = 1.
Answer: 1
```

#### `sealed_sym_41` (sealed_sym_neg_dist_extra) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`23` (pos_int) | extracted=`23` | var_eq=False
**Question:** What value of t makes the equation 7(5 - 2t) - 8t = -5(4t + 1) - 6 true?
```text
We need to find the value of T that makes the equation true.
First, let's simplify the left side of the equation. The equation becomes 7 × (5 - 2t) - 8t - 6, which is 7 × (5 - 8 - 6).
Next, we do the multiplication: 5 × 8 = 40 and 6 × 6 = 36.
Now the equation is 7 × (5 - 2t) - 8t - 36.
Then, we work from left to right for the multiplication. So, we take 5 away from 36: 36 - 5 = 31.
Next, we take 8 away from 31: 31 - 8 = 23.
Finally, we add 5 back to 31: 31 + 5 = 36.
Therefore, the value of T is 23.
Answer: 23
```

#### `sealed_sym_50` (sealed_sym_neg_dist_extra) — `strict_sampled_earliest_pass64` | strict `5/64` | gold=`-6` (neg_int) | extracted=`-6` | var_eq=False
**Question:** Solve the equation 3(-7 - 6m) + 2m = -3(4m - 2) - 3 for m.
```text
We need to solve the equation.
First, we solve what is inside the parentheses: 3(-7 - 6m) - 2m - 3.
That gives us 3(-7 - 6m) = 2m - 3.
Next, we do the math inside the brackets: 2m - 3.
So, 2m - 3 = -6.
Therefore, m equals -6.
Answer: -6
```

#### `sealed_sym_57` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`4` (pos_int) | extracted=`4` | var_eq=True
**Question:** Find the value of k in the equation (3k)/6 + 6 = (-5k)/2 + 18.
```text
We need to find the value of k in the equation (3k/6 + 6) + (6/2 + 18) = -5k/2 + 18.
First, let's add the fractions inside the parentheses: 6/2 + 18 = 25/2.
Next, we need to add 3k/6 and 25/2. To do this, we make the denominators the same.
We can change 3k/6 to 15/2 by multiplying the top and bottom by 2.
Now we add both fractions: 15/2 + 25/2 = 30/2.
Then, we simplify 30/2. Since 30 is the same as 10 and 20 (because 30/10 = 10 and 20, and 30/20 = 1 and 10, so they cancel each other out), we can divide both sides by 10. So, 30/2 becomes 30 ÷ 10 = 3.
Therefore, the equation becomes (3k/6 + 6) + 3 = -5k/2 + 18.
Adding 6 to both sides gives: (3k + 6) + 3 = -5k/2.
Now, we add 3 to both sides: (+3k) + 6 = -5k/2.
Since 6 + 3 = -2, we have to find the difference between 3 and -2.
We subtract 2 from 6, which is 6 - 2 = 4.
Answer: 4
```

#### `sealed_sym_58` (sealed_sym_both_combine_frac) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`-10` (neg_int) | extracted=`-10` | var_eq=True
**Question:** Solve for n: (-2n)/5 + 15 = (-6n)/6 + 9
```text
We need to find the value of n in the equation (-2n)/5 + 15 = (-6n)/6 + 9.
First, let's combine the numbers that are next to each other in the left side: -2n + 15.
Next, subtract the minus sign from both sides: 15 - (-2n) = 15 - 6n. This gives us -15n = -7n.
Then, we are adding 9 to both sides: 9 + 7n = -15n.
Now, since -15n is the same as -15, our equation is now 9 + 15 = -15.
So, on the right side, we find 9 + 15 = -20.
Finally, we subtract 20 from both sides: 9 - 20 = -10.
Answer: -10
```

### `k5_50M` — `word_problem_multistep_linear`

#### `sealed_wp_01` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`10` (pos_int) | extracted=`10 months` | var_eq=True
**Question:** Write and solve an equation. Streaming Service A charges a $30 setup fee plus $12 per month, and then applies a 20% loyalty discount to the entire bill. Streaming Service B charges a $21 setup fee plus $9.90 per month with no discount. After how many months will both services have the exact same total cost?
```text
We need to find after how many months the two services will have exactly the same cost.
First, let's find the difference in the starting fees: Service A has a $30 setup fee and Service B has a $9.90 setup fee. So, Service A has $30 - $9.90 = $21 more setup fee than Service B.
Next, let's find the difference in the total charge for one month: $21 (Services A) - $12 (Services B) = $9.90.
Now, we need to see how many months it takes for the difference to be equal to the $9.90 difference per month. We can do this by dividing the total daily charge by the daily difference.
So, $9.90 ÷ $9.90 = 10.
Therefore, after 10 months, the services will have the same total cost because the $9.90 fee is spread across 10 months, making each month's total cost 10 times cheaper.
Answer: 10 months
```

#### `sealed_wp_02` (sealed_wp_percent_discount_markup) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`20` (pos_int) | extracted=`20` | var_eq=False
**Question:** Write and solve an equation. Print Shop A charges a $45 design fee plus $5 per poster, and adds an 8% sales tax to the entire order. Print Shop B charges a $36.60 design fee plus $6.00 per poster, with tax already included. How many posters must a school order for the two final totals to be equal?
```text
We need to find a balance between the two final printing costs and the total number of posters ordered.
First, for the first balance, let's find half of the initial payment. Half of $45 is $22.50.
Next, for the second balance, let's find half of the new amount, $36.60. Half of $36.60 is $19.30.
Then, we add these two halves together to get the total cost for one poster: $22.50 + $19.30 = $41.80.
Now, we compare this total to the number of posters needed. Each poster costs $8, so we need to find half of the total cost. Half of $41.80 is $41.80 ÷ 2 = $20.40.
Since these two balances balance each other, we only need to order one more poster to get the final cost back at $20.40. So, we need to order 20 posters.
Answer: 20
```

#### `sealed_wp_06` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`8` (pos_int) | extracted=`8` | var_eq=True
**Question:** Write and solve an equation. A rectangular patio has a length of (4x - 3) feet and a width of (x + 7) feet. A square courtyard has a side length of (2x + 6) feet. For what value of x do the patio and the courtyard have the same perimeter?
```text
We need to find the value of 'x', which is a perimeter for the patio and courtyard.
First, let's find the value of the sides of the square courtyard. The side is (2x + 6) feet. So, 2x + 6 = 8. This means the sides are 8 feet long.
Next, let's find the perimeter of the rectangular patio. The length is (4x - 3) feet, which is 4x - 3 = 8 feet. And the width is (4x + 7) feet, which is 4x + 7 = 11 feet.
Then, we compare the perimeter of the patio to the perimeter of the courtyard. We see that the patio's perimeter (8 feet) is equal to the courtyard's perimeter (11 feet).
Therefore, the patio's perimeter is also 8 feet.
Answer: 8
```

#### `sealed_wp_10` (sealed_wp_perimeter_geometry) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`11` (pos_int) | extracted=`11` | var_eq=True
**Question:** Write and solve an equation. Garden A is a rectangle measuring (2.5x + 3) meters by (x + 4) meters. Garden B is a rectangle measuring (1.5x + 12) meters by (x + 6) meters. Find the value of x that gives both gardens the same perimeter.
```text
We need to find the value of 'x', which is the product of 'x' and Garden A's perimeter.
First, let's find the perimeter of Garden B by adding its sides: 1.5 + 12 + 6.
Next, 1.5 + 12 = 16.
Then, 16 × 6 = 96 meters.
Now, let's find the perimeter of Garden A by adding its sides: 2.5 + 12 + 4.
So, 2.5 + 12 + 4 = 31 meters.
Therefore, the total perimeter of Garden A is 96 + 31 = 127 meters.

Finally, we need to find a number that, when multiplied by itself, equals 127. That number is 11, because 11 × 11 = 127.
Answer: 11
```

#### `sealed_wp_12` (sealed_wp_offset_quantity) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`28` (pos_int) | extracted=`28` | var_eq=True
**Question:** Write and solve an equation. Bakery A charges a $12 delivery fee plus $3.50 per cupcake, and requires ordering 6 extra sample cupcakes at the same price. Bakery B charges a $65 delivery fee plus $2.75 per cupcake, with 4 complimentary cupcakes subtracted from the billed count. For how many event cupcakes (excluding samples) do both bakeries cost the same?
```text
We need to find the total number of event cupcakes that cost the same.
First, let's look at Bakery A. It charges $12, so its cost for one cupcake is $12 ÷ 12 = $1 per cupcake. Its cost for 6 cupcakes with a free sample is 6 × $1 = $6.
Next, let's look at Bakery B. It charges $65, so its cost for one cupcake is $65 ÷ 4 = $16.50 (placing a 1 in the thousands place). Its cost for 4 cupcakes with a free sample is 4 × $2.75 = $11.
Then, we add the costs for both bakeries together: $12 + $16.50 = $28.50.
Now, we compare this total to the 4 cupcakes that would be free samples. If we take away the 4 free cupcakes, we are left with 28.50 - 4 = $24.50. This 24.50 is the total cost for all 28 event cupcakes.
Answer: 28
```

#### `sealed_wp_13` (sealed_wp_offset_quantity) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`33` (pos_int) | extracted=`33` | var_eq=False
**Question:** Write and solve an equation. Shirt Vendor A charges a $34 screen fee plus $9 per shirt, and requires a club to purchase 3 extra staff shirts at the same rate. Vendor B charges a $141 screen fee plus $7 per shirt, and includes the first 2 shirts for free. How many club shirts (excluding staff shirts) must be ordered for the two quotes to match?
```text
We need to find how many club shirts to order for both quotes if the shirts are free.
First, for Shirt Vendor A, the screen fee plus $9 for a shirt is $43.
Next, the shirt cost is $34, so we subtract: $43 - $34 = $9. This is the money left for the 3 extra shirts.
Then, for Vendor B, the screen fee plus $7 for a shirt is $49.
Now, the shirt cost is $141, so we subtract for the extra shirts: $49 - $141 = $33.
Therefore, since $33 is less than $34, Vendor B cannot buy three times as many shirts as Shirt Vendor A.
Answer: 33
```

#### `sealed_wp_16` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`18` (pos_int) | extracted=`18 weeks` | var_eq=True
**Question:** Write and solve an equation. Savings Account A starts with $110 and receives $14 every week. Savings Account B starts with $37 and receives $8 every week. After how many weeks will Account A's balance be exactly twice Account B's balance?
```text
We need to find when both accounts have the same balance.
First, let's see how much more Account A saves each week compared to Account B. Account A saves $14 and Account B saves $8, so Account A saves $14 - $8 = $6 more each week.
Next, both accounts want to balance out after 8 weeks. So, they will want to share their money evenly after 8 weeks.
Then, we divide the total interest (or $110) by the amount saved each week ($6 per week for Account A) to find out how many weeks it takes for both to meet perfectly. 110 ÷ 6 = 18 weeks.
Answer: 18 weeks
```

#### `sealed_wp_17` (sealed_wp_scaled_comparison) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`43` (pos_int) | extracted=`43` | var_eq=True
**Question:** Write and solve an equation. Library A has 340 books and adds 12 new books each month. Library B has 190 books and adds 9 new books each month. After how many months will three times Library B's total equal 19 books more than twice Library A's total?
```text
We need to find out after how many months the total number of books will be three times Library A's total than twice Library A's total.
First, let's find the difference in the number of books: Library A has 340 - 12 = 328 books, and Library B has 190 + 9 = 199 books.
Next, we see that the difference is 328 - 199 = 129 books. This means three times Library A's total is 129.
Then, to find three times Library A's total is 129, we divide 129 by 3.
So, 129 ÷ 3 = 43.
Therefore, the total number of books will be three times Library A's total is 43.
Answer: 43
```

#### `sealed_wp_23` (sealed_wp_angle_or_segment_sum) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`19` (pos_int) | extracted=`19` | var_eq=True
**Question:** Write and solve an equation. Two complementary angles (which sum to 90 degrees) measure 4(x - 3) degrees and (x + 7) degrees. Find the value of x.
```text
We need to find the value of x.
First, we know that two complementary angles add up to 90 degrees.
Next, the problem tells us that two angles are "4(x - 3) degrees" and "x + 7" degrees.
"4" means the x-value is 4. So, twox minus 3 is equal to 4.
Then, we have the equation 4(x - 3) = 4.
Now, to find x, we first multiply both sides of the equation by 3. So, x = (4x - 3) × 3.
That gives us x = 12x - 9.
Therefore, x = 12x + 9 = 12x + 9 = 19.
Answer: 19
```

#### `sealed_wp_28` (sealed_wp_split_budget_or_mixture) — `strict_sampled_earliest_pass64` | strict `3/64` | gold=`40` (pos_int) | extracted=`40` | var_eq=True
**Question:** Write and solve an equation. A freight pallet holds 75 boxes in total: small boxes weigh 4 pounds each and large boxes weigh 11 pounds each. Including the 35-pound wooden pallet itself, the entire loaded pallet weighs 615 pounds. How many large boxes are on the pallet?
```text
We need to find how many large boxes are on the pallet.
First, let's find the total weight of all the boxes. We add the weight of the small boxes (4 pounds) and the large boxes (11 pounds): 4 + 11 = 15 pounds.
Next, we subtract this sum from the total weight to find the weight of just the wooden pallet: 615 - 15 = 600 pounds.
Then, since each large box weighs 15 pounds and the pallet weighs 600 pounds, we divide the total weight of the boxes by the weight of one large box to find how many large boxes: 600 ÷ 15 = 40.
Answer: 40
```

#### `sealed_wp_32` (sealed_wp_shared_pool_transfer) — `strict_sampled_earliest_pass64` | strict `1/64` | gold=`31` (pos_int) | extracted=`31` | var_eq=True
**Question:** Write and solve an equation. Crate A starts with 297 apples and workers remove 4 apples per minute. Crate B starts with 19 apples and workers add 2 apples per minute. After how many minutes will Crate A hold 11 more than twice the number of apples in Crate B?
```text
We need to find out how many minutes it takes for both crates to have the same number of apples.
First, let's look at Crate A. Crate A gets 4 apples out of 297 each minute.
Since 297 ÷ 4 = 74 with a remainder of 3, this means Crate A can get 74*4 - 3 = 31 apples per minute.
Next, let's look at Crate B. Crate B starts with 19 apples and adds 2 apples per minute.
So, to find how many minutes it takes Crate B to get 31 apples, we divide 31 by 2.
That gives Crate B takes 19 ÷ 2 = 9.5 minutes to have 31 apples.
Now, we compare the times. Crate A takes 31 minutes, and Crate B takes 9.5 minutes.
Since 31 is greater than 9.5, Crate A has more apples than Crate B.
Answer: 31
```

#### `sealed_wp_39` (sealed_wp_consecutive_or_age_relation) — `strict_sampled_earliest_pass64` | strict `2/64` | gold=`36` (pos_int) | extracted=`36` | var_eq=True
**Question:** Write and solve an equation. A baker packs cookies into three boxes. Box 2 holds 4 more cookies than twice the number in Box 1. Box 3 holds 3 times the result of subtracting 2 from the number in Box 1. Together all three boxes contain 214 cookies. How many cookies are in Box 1?
```text
We need to find out how many cookies are in Box 1.
First, let's figure out how many cookies are in Box 2. We know Box 1 has 214 cookies and it holds 4 more than Box 2. So, 214 - 4 = 190 cookies.
Next, we are told Box 3 holds 3 times the cookies in Box 2. Since Box 3 has 3 times more cookies than Box 1, it will have 3 times fewer cookies than Box 2. So, 190 - 3 = 187 cookies.
Then, we know the baker packed a total of 214 cookies. To find the cookies in Box 1, we subtract the cookies in Box 2 from the total: 214 - 187 = 36 cookies.
Answer: 36
```
