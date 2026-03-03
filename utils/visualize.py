import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from skimage.transform import resize as imresize


def normalize_pwm(pwm, factor=None, MAX=None):
    if MAX is None:
        MAX = np.max(np.abs(pwm))
    pwm = pwm / MAX
    if factor:
        pwm = np.exp(pwm * factor)
    norm = np.outer(np.ones(pwm.shape[0]), np.sum(np.abs(pwm), axis=0))
    return pwm / norm


def get_nt_height(pwm, height, norm):
    def entropy(p):
        s = 0
        for i in range(len(p)):
            if p[i] > 0:
                s -= p[i] * np.log2(p[i])
        return s

    num_nt, num_seq = pwm.shape
    heights = np.zeros((num_nt, num_seq))
    for i in range(num_seq):
        if norm == 1:
            total_height = height
        else:
            total_height = (np.log2(num_nt) - entropy(pwm[:, i])) * height

        heights[:, i] = np.floor(pwm[:, i] * np.minimum(total_height, height * 2))

    return heights.astype(int)


def seq_logo(pwm, height=30, nt_width=10, norm=0, alphabet='rna', colormap='standard'):
    acgu_path = './acgu.npz'
    chars = np.load(acgu_path, allow_pickle=True)['data']
    heights = get_nt_height(pwm, height, norm)
    num_nt, num_seq = pwm.shape
    width = np.ceil(nt_width * num_seq).astype(int)

    max_height = height * 2
    logo = np.ones((max_height, width, 3)).astype(int) * 255
    for i in range(num_seq):
        nt_height = np.sort(heights[:, i])
        index = np.argsort(heights[:, i])
        remaining_height = np.sum(heights[:, i])
        offset = max_height - remaining_height

        for j in range(num_nt):
            if nt_height[j] <= 0:
                continue
            # resized dimensions of image
            nt_img = imresize(chars[index[j]], output_shape=(nt_height[j], nt_width)) * 255
            # if j==0:
            #     print(nt_img[:,:,0])
            #   print(chars[index[j]][:,:,0])
            # determine location of image
            height_range = range(remaining_height - nt_height[j], remaining_height)
            width_range = range(i * nt_width, i * nt_width + nt_width)
            # 'annoying' way to broadcast resized nucleotide image
            if height_range:
                for k in range(3):
                    for m in range(len(width_range)):
                        logo[height_range + offset, width_range[m], k] = nt_img[:, m, k]

            remaining_height -= nt_height[j]

    return logo.astype(np.uint8)


def plot_saliency(X, W, nt_width=100, norm_factor=3, str_null=None, outdir="results/"):
    # Filter out zero-padding
    plot_index = np.where(np.sum(X[:4, :], axis=0) != 0)[0]
    num_nt = len(plot_index)
    trace_width = num_nt * nt_width
    trace_height = 400  # You can dynamically adjust this based on sequence length

    # Adjust figure size based on sequence length
    figsize_width = trace_width / 100  # Adjust width dynamically
    figsize_height = 2  # Keep height constant or adjust as needed

    # Create figure with dynamic size
    fig = plt.figure(figsize=(figsize_width, figsize_height))
    gs = gridspec.GridSpec(nrows=3, ncols=1, height_ratios=[1, 0.5, 1])

    seq_str_mode = False
    if X.shape[0] > 4:
        seq_str_mode = True
        assert str_null is not None, "Null region is not provided."

    # Sequence logo
    img_seq_raw = seq_logo(X[:4, plot_index], height=nt_width, nt_width=nt_width)
    seq_sal = normalize_pwm(W[:4, plot_index], factor=norm_factor)
    img_seq_sal_logo = seq_logo(seq_sal, height=nt_width * 5, nt_width=nt_width)
    img_seq_sal = imresize(W[:4, plot_index], output_shape=(trace_height, trace_width))

    if seq_str_mode:
        # Structure line
        str_raw = X[4, plot_index]
        if str_null.sum() > 0:
            str_raw[str_null.T == 1] = -0.01

        line_str_raw = np.zeros(trace_width)
        for v in range(str_raw.shape[0]):
            line_str_raw[v * nt_width:(v + 1) * nt_width] = (1 - str_raw[v]) * trace_height

        # Structure saliency logo
        str_sal = W[4, plot_index].reshape(1, -1)
        img_str_sal = imresize(str_sal, output_shape=(trace_height, trace_width))

    # Plot sequence logos and saliency
    # ax = fig.add_subplot(gs[0, 0])
    # ax.axis('off')
    # ax.imshow(img_seq_sal_logo)
    # plt.text(x=trace_width - 400, y=10, s='PhaseRNA', fontsize=4)

    from matplotlib.colors import LinearSegmentedColormap

    cmap_soft = LinearSegmentedColormap.from_list(
        'coolwarm_soft',
        [
            '#5182B6',
            '#F7F7F7',
            '#B82B27'
        ],
        N=256
    )

    ax = fig.add_subplot(gs[0, 0])
    ax.axis('off')
    ax.imshow(img_seq_sal, cmap=cmap_soft)

    ax = fig.add_subplot(gs[1, 0])
    ax.axis('off')
    ax.imshow(img_seq_raw)

    if seq_str_mode:
        ax = fig.add_subplot(gs[2, 0])
        ax.axis('off')
        ax.imshow(img_str_sal, cmap='coolwarm')
        ax.plot(line_str_raw, '-', color='r', linewidth=1, scalex=False, scaley=False)

        # Plot black line to hide the -1(NULL structure score)
        x = (np.zeros(trace_width) + (1 + 0.01)) * trace_height + 1.5
        ax.plot(x, '-', color='white', linewidth=1.2, scalex=False, scaley=False)

    # Adjust the layout to ensure no overlap but parts touch
    plt.subplots_adjust(wspace=0, hspace=0.05)  # small vertical gap between subplots

    # save figure
    filepath = outdir
    fig.savefig(filepath, format='png', dpi=300, bbox_inches='tight')
    plt.close('all')


def plot_roc_curve():
    plt.figure(figsize=(8, 6))
    for file, label in zip(FILE_LIST, LABELS):
        y_true, y_prob = load_results(file)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig("draw/perturb_roc_curve.svg", dpi=300)
    plt.show()


def plot_pr_curve():
    plt.figure(figsize=(8, 6))
    for file, label in zip(FILE_LIST, LABELS):
        y_true, y_prob = load_results(file)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f'{label} (AUC = {pr_auc:.2f})')
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig("draw/perturb_precision_recall_curve.svg", dpi=300)
    plt.show()


def plot_radar_chart():
    import numpy as np

    metrics = ['AUC', 'Precision', 'Recall', 'F1']
    values_all = []

    for file in FILE_LIST:
        y_true, y_prob = load_results(file)
        y_pred = (y_prob >= 0.5).astype(int)
        this_auc = auc(*roc_curve(y_true, y_prob)[:2])
        this_precision = precision_score(y_true, y_pred)
        this_recall = recall_score(y_true, y_pred)
        this_f1 = f1_score(y_true, y_pred)
        values_all.append([this_auc, this_precision, this_recall, this_f1])

    
    labels = np.array(metrics)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for values, label in zip(values_all, LABELS):
        stats = values + values[:1]
        ax.plot(angles, stats, label=label)
        ax.fill(angles, stats, alpha=0.15)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_title("Model Performance Radar Chart")
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig("draw/perturb_radar_chart.svg", dpi=300)
    plt.show()
