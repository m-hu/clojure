;; Generic floating-point code for interpreter hot-text training: running
;; statistics, numeric integration, Newton iteration, a dense matrix-vector
;; product, and double-valued filters, sorts and reductions. Binary ops and
;; comparisons run on locals, constants and captured doubles, inside loops
;; long enough for the loop tier. It reads no input.

(defn running-stats
  "Mean, sample variance, minimum and maximum of the first n values of f."
  [n f]
  (loop [i 0 mean 0.0 m2 0.0 lo 1.0E300 hi -1.0E300]
    (if (< i n)
      (let [x (f i)
            delta (- x mean)
            mean2 (+ mean (/ delta (double (inc i))))
            m2b (+ m2 (* delta (- x mean2)))]
        (recur (inc i) mean2 m2b (min lo x) (max hi x)))
      [mean (if (> n 1) (/ m2 (double (dec n))) 0.0) lo hi])))

(defn simpson
  "Simpson's rule for f over [a, b] with n (even) panels."
  [f a b n]
  (let [h (/ (- b a) (double n))]
    (loop [i 0 acc 0.0]
      (if (<= i n)
        (let [x (+ a (* h (double i)))
              w (if (or (== i 0) (== i n)) 1.0 (if (odd? i) 4.0 2.0))]
          (recur (inc i) (+ acc (* w (f x)))))
        (* (/ h 3.0) acc)))))

(defn newton-sqrt
  "Square root of a by Newton iteration, to about 1e-12 absolute."
  [a]
  (loop [x (if (> a 1.0) a 1.0) k 0]
    (let [nx (* 0.5 (+ x (/ a x)))]
      (if (or (> k 40) (< (Math/abs (- nx x)) 0.000000000001))
        nx
        (recur nx (inc k))))))

(defn mat-vec
  "Dense matrix-vector product with double entries."
  [m v]
  (mapv (fn [row] (reduce + 0.0 (map * row v))) m))

(defn samples
  "n doubles on a deterministic grid."
  [n]
  (mapv (fn [i] (* 0.25 (double (mod (* i 37) 101)))) (range n)))

(let [xs (samples 300)
      k 12.5
      scale 0.5
      big (filterv (fn [x] (> x k)) xs)
      small (vec (keep (fn [x] (when (< x 3.0) (* x scale))) xs))
      ordered (sort xs)
      by-neg (sort-by (fn [x] (- 0.0 x)) xs)
      total (reduce + 0.0 xs)
      peak (reduce max xs)
      first-over (some (fn [x] (when (> x 40.0) x)) xs)
      shifted (map (fn [x] (+ x k)) xs)]
  (println (count big) (count small) (first ordered) (first by-neg)
           total peak first-over (reduce min shifted)))

(println (running-stats 500 (fn [i] (* 0.1 (double i)))))
(println (simpson (fn [x] (* x x)) 0.0 3.0 64))
(println (newton-sqrt 2.0) (newton-sqrt 1.0E6))
(println (mat-vec [[1.0 2.0 0.5] [3.0 4.0 -1.0]] [0.5 -1.5 2.0]))

(let [k 0.75]
  (loop [i 0 acc 0.0 pos 0 neg 0]
    (if (< i 4000)
      (let [x (* 0.001 (double i))
            y (- k x)]
        (recur (inc i)
               (+ acc (* x y))
               (if (> y 0.0) (inc pos) pos)
               (if (<= y 0.0) (inc neg) neg)))
      (println acc pos neg))))
