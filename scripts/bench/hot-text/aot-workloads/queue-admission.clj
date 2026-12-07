;; A generic active queue-management simulation for AOT layout training.
(require '[clojure.string :as str])
(def SCALE 100)
(def MODULUS (bit-shift-left 1 24))

(defn- parse-ticks [text]
  (mapv #(Long/parseLong %) (str/split (str/trim text) #"\s+")))

(defn- red-advance [{:keys [num den] :as state} tick]
  (loop [queue (:queue state) mean (:mean state) clock (:clock state)]
    (if (> clock tick)
      (assoc state :queue queue :mean mean :clock clock)
      (if (pos? queue)
        (recur (dec queue) mean (inc clock))
        (recur queue (quot (* mean (- den num)) den) (inc clock))))))

(defn- red-arrive [{:keys [num den low high pnum pden limit queue mean drops seed] :as state}]
  (let [mean (quot (+ (* mean (- den num)) (* num queue SCALE)) den)]
    (cond
      (= queue limit) [(assoc state :mean mean :drops 0) "shed"]
      (< mean (* low SCALE)) [(assoc state :mean mean :queue (inc queue) :drops 0) "keep"]
      (>= mean (* high SCALE)) [(assoc state :mean mean :drops 0) "shed"]
      :otherwise
      (let [drops (inc drops)
            distance (- mean (* low SCALE))
            span (* (- high low) SCALE)]
        (if (>= (* drops pnum distance) (* pden span))
          [(assoc state :mean mean :drops 0) "shed"]
          (let [seed (mod (+ (* 69069 seed) 1) MODULUS)]
            (if (< (* seed (- (* pden span) (* drops pnum distance)))
                   (* MODULUS pnum distance))
              [(assoc state :mean mean :drops 0 :seed seed) "shed"]
              [(assoc state :mean mean :queue (inc queue) :drops drops :seed seed)
                "keep"])))))))

(defn- redrun [state ticks]
  (reduce (fn [[state events] tick]
            (let [[next-state event] (red-arrive (red-advance state tick))]
              [next-state (conj events event)]))
          [state []]
          ticks))

(def initial-state {:num 2 :den 16 :low 5 :high 50 :pnum 3 :pden 7 :limit 4
                    :queue 1 :mean 100 :drops 0 :seed 7 :clock 0})
(let [input (slurp *in*)
      text (if (str/blank? input) (str/join " " (range 0 2000 3)) input)]
  (when-not (str/blank? text)
    (let [ticks (parse-ticks text)
          [state events] (redrun initial-state (take 500 (drop 10 ticks)))]
      (println (str/join " " (conj events (str "FINAL " (:queue state) " " (nth ticks 0))))))))
