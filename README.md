# Eight modes · A GAN diagnostic lab

Can a generator have perfect conditional entropy while missing most of its targets? Run the interactive example and set active modes to eight and off-target share to 90%. Entropy stays at one, yet no mode clears the coverage threshold.

Run `python3 -m http.server 8000 --bind 127.0.0.1` here and open [the lab](http://127.0.0.1:8000/). Test with `npm test` on Node 22+. No package downloads needed.

The diagram is deterministic geometry. It illustrates a diagnostic from my [GAN work](https://hadao.dev/projects/#gan) independently of model training. It contains no recovered assistantship results or trained samples.

- A point counts within 0.35 of a target. Coverage requires strictly more than 2% of all points at that target.
- modeMetrics computes entropy among assigned points divided by ln(8). allocation uses natural units without normalization.
- The optional trajectory validator checks the structure of exported samples. Model names are schema labels only. Conditional GANs use labels and require a separate comparison. The trainer and exporter are outside this demo.
