# legacy/ —— 早期版本，不参与运行

这三个文件是面板做出来之前的**命令行试验版**，留着是为了对照当时怎么调坐标的，**现在跑批不走它们**：

| 文件 | 当时的用途 | 现在的替代 |
|---|---|---|
| `main.py` | `python main.py scan/cook` 命令行干跑 | 面板（`cook_panel.py`）+ `cook_main.py` |
| `actions.py` | 探索界面点击层（切厨具/放料/开始） | `mp/cooking_task.py` 的 `CookingRunner` |
| `recipes.py` | 配方数据读取与选料策略 | `mp/cooking_task.py` + `data/原始_catalog.json` |

⚠️ `main.py` 里的 `set_utensil(guard, hwnd, ocr, utensil)` 是旧签名（4 个参数），
`actions.py` 里已经是 3 个参数，**这对组合现在直接跑会报错**，别拿它当参考改现在的代码。
