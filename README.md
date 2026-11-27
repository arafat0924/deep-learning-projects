<p align="center">
  <img src="docs/readme/banner.jpg" width="100%" alt="Deep Learning Projects">
</p>

<h1 align="center">Deep Learning Projects</h1>

<p align="center">Four neural networks, from a handwritten backprop MLP to a small GPT</p>

<p align="center">
  <img src="docs/readme/badge_python.svg" alt="python 3.12">
  <img src="docs/readme/badge_backprop.svg" alt="backprop by hand">
  <img src="docs/readme/badge_projects.svg" alt="4 projects">
  <img src="docs/readme/badge_license.svg" alt="MIT license">
</p>

<hr>

<h3 align="center">About</h3>

<table align="center">
  <tr>
    <td>
      <table>
        <tr><td>🎓 <b>Course</b></td><td>Deep Learning</td></tr>
        <tr><td>🏫 <b>University</b></td><td>Sichuan University</td></tr>
        <tr><td>🐍 <b>Tools</b></td><td>Python, NumPy, PyTorch, MATLAB</td></tr>
        <tr><td>💻 <b>Hardware</b></td><td>A laptop CPU, no GPU</td></tr>
        <tr><td>👤 <b>Made by</b></td><td>Md. Arafat Hosen</td></tr>
      </table>
    </td>
    <td align="center">
      <img src="https://github.com/arafat0924.png?size=256" width="128" alt="Md. Arafat Hosen">
    </td>
  </tr>
</table>

<p align="justify">
These are the projects I built for my Deep Learning course this semester. I did not want to only call a
library and read the accuracy, I wanted to see what actually happens inside a network. So in two of the
projects I wrote the forward pass and backpropagation myself in NumPy, with no autodiff, and checked the
gradients against finite differences before trusting them.
</p>

<p align="justify">
Each project asks one clear question and answers it with a number I measured. Can a plain MLP turn a
picture of a digit into sound? Does an autoencoder help when only 10% of the images have labels? Can a
recurrent net learn a hidden rule from 20 examples? What does a small GPT write after training on Tang
poems? When the answer was less impressive than I hoped, the project README says so.
</p>

<hr>

<h3 align="center">Projects</h3>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <a href="01-digits-to-speech"><img src="docs/readme/card_speech.jpg" width="400" alt="Digit to speech"></a><br>
      <b><a href="01-digits-to-speech">Digit to Speech</a></b><br>
      <sub>An MNIST image goes in, a spoken digit comes out</sub>
    </td>
    <td align="center" width="50%">
      <a href="02-autoencoder-few-labels"><img src="docs/readme/card_autoencoder.jpg" width="400" alt="Autoencoder with few labels"></a><br>
      <b><a href="02-autoencoder-few-labels">Autoencoder, Few Labels</a></b><br>
      <sub>Jaguar or tiger when only 40 images are labeled</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="03-rnn-sequence-completion"><img src="docs/readme/card_rnn.jpg" width="400" alt="RNN sequence completion"></a><br>
      <b><a href="03-rnn-sequence-completion">RNN Sequence Completion</a></b><br>
      <sub>Backprop through time written by hand</sub>
    </td>
    <td align="center" width="50%">
      <a href="04-tang-poem-gpt"><img src="docs/readme/card_gpt.jpg" width="400" alt="Tang poem GPT"></a><br>
      <b><a href="04-tang-poem-gpt">Tang Poem GPT</a></b><br>
      <sub>A small GPT writes a poem, then it goes into Bengali</sub>
    </td>
  </tr>
</table>

<hr>

<h3 align="center">Results</h3>

<table align="center">
  <tr><th align="left">Project</th><th align="left">What I measured</th><th align="left">Built with</th></tr>
  <tr><td><b>01</b> Digit to Speech</td><td>Train MSE fell from 0.4779 to 0.0070 in 300 updates, held out “6” predicted correctly</td><td>NumPy, MATLAB</td></tr>
  <tr><td><b>02</b> Autoencoder</td><td>Macro F1 rose from 55.0% to 63.3% with pretraining</td><td>PyTorch</td></tr>
  <tr><td><b>03</b> RNN</td><td>5 of 5 unseen sequences, 100% on 20 random seeds, gradient error 5.5e-08</td><td>NumPy</td></tr>
  <tr><td><b>04</b> Tang GPT</td><td>8.4M parameters, validation loss 9.05 to 5.77 in 31 CPU minutes</td><td>PyTorch</td></tr>
</table>

<hr>

<h3 align="center">How It Works</h3>

<p align="justify">
The first project is a five layer sigmoid network, 784 inputs and 2,983 outputs, where every output neuron is
one audio sample. The forward pass stores each layer's activations and the backward pass walks the chain
rule from the MSE loss back to the first weight matrix, so about 9.4M weights learn in 28 seconds on a CPU.
The RNN uses the same idea unrolled over time: the error at step six flows back through every earlier hidden
state, and a finite difference check confirms each gradient before training starts.
</p>

<p align="justify">
The autoencoder project trains a small conv network to rebuild 408 images without looking at labels, then
reuses its encoder for a classifier that sees only 40 labeled images. Without pretraining the classifier
called almost everything a jaguar, and with it the predictions became balanced. The last project trains a
character level Transformer on about 37k Tang poems. The model code comes from
<a href="https://github.com/dengfeng-ai/tangshi-gpt">tangshi-gpt</a> by Zhou Dengfeng under the MIT License,
and my part was the CPU training run, the generated poem, the layer by layer parameter count and the
Bengali translation.
</p>

<h3 align="center">Built With</h3>

<p align="center">
  <img src="docs/readme/built_with.svg" alt="NumPy, PyTorch, MATLAB, SciPy, Matplotlib, Pillow">
</p>

<hr>

<h3 align="center">Run It</h3>

```bash
git clone --recurse-submodules https://github.com/arafat0924/deep-learning-projects.git
cd deep-learning-projects
pip install -r requirements.txt
```

<p align="justify">
Every folder has its own README with the exact commands, the settings I used and the full results. The
datasets and trained weights are not in the repo because they are too large. Project 01 downloads its own
data with <code>prepare_data.py</code>, project 02 links to the Kaggle dataset, project 03 needs no data at all,
and project 04 gets the poems from the submodule.
</p>

<hr>

<p align="center">Made by <b><a href="https://arafatcodes.dev">Md. Arafat Hosen</a></b> 🧠</p>
