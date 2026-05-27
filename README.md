<h1 align="center"> <p>Fine-Tuning Without Forgetting In-Context Learning: A Theoretical Analysis of Linear Attention Models</p></h1>

<h3 align="center">
    <p>Chungpa Lee, Jy‑yong Sohn, Kangwook Lee</p>
    <p>Yonsei University, University of Wisconsin-Madison</p>
    <!-- <a href="https://">
        <img src="https://img.shields.io/badge/paper-blue.svg" alt="paper">
    </a> -->
    <a href="https://arxiv.org/abs/2602.23197">
        <img src="https://img.shields.io/badge/arXiv-b31b1b.svg" alt="arXiv">
    </a>
</h3>

Transformer-based large language models exhibit in-context learning, enabling adaptation to downstream tasks via few-shot prompting with demonstrations. In practice, such models are often fine-tuned to improve zero-shot performance on downstream tasks, allowing them to solve tasks without examples and thereby reducing inference costs. However, fine-tuning can degrade in-context learning, limiting the performance of fine-tuned models on tasks not seen during fine-tuning. Using linear attention models, we provide a theoretical analysis that characterizes how fine-tuning objectives modify attention parameters and identifies conditions under which this leads to degraded few-shot performance. We show that fine-tuning all attention parameters can harm in-context learning, whereas restricting updates to the value matrix improves zero-shot performance while preserving in-context learning. We further show that incorporating an auxiliary few-shot loss enhances in-context learning primarily on the target task, at the expense of degraded in-context learning ability on tasks not seen during fine-tuning. We provide empirical evidence from synthetic and real-world datasets consistent with the qualitative predictions of our theory.


## Citation

```tex
@InProceedings{lee2026preserving,
  title={Fine-Tuning Without Forgetting In-Context Learning: A Theoretical Analysis of Linear Attention Models},
  author={Lee, Chungpa and Sohn, Jy-yong and Lee, Kangwook},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning},
  year={2026}
}
```
