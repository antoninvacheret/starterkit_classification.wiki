# Antineutrino classification Exercise

Page summary:

This exercise involves repeating a simple version of the IBD analysis that was conducted with the first SoLid experiment detector module SM1. This exercise is done exclusively in Python, without using any ROOT libraries and with the aim of introducing the basic classification tools and techniques that are use in most classification problems. 

## Learning outcomes

* Familiarity with experimental Inverse beta decay (IBD) signal and background rates and shapes.

* Plotting techniques using Matplotlib.

* Implementing machine learning techniques using Scikit learn and comparing to simple cut and count analysis. 

## Preliminaries 

* Following the analysis talks from the workshop, and/or read the IBD analysis note.

* Analysis experience in Python.

## Datasets and format

The data sets used for the analysis:

* IBD Simulation ```IBD_sim_signal_nonshifted.npy```: simulated in g4, propagated through the readout simulation, and reconstructed into IBD candidates using Saffron1. 

* Reactor On ```IBD_on_nonshifted.npy```: IBD candidates from the reactor **on** period, so reactor on background plus any signal.

* Reactor Off ```IBD_off_nonshifted.npy```: IBD candidates from the reactor **off** period, so reactor off background only.

* Reactor On Shifted ```IBD_on_shifted.npy```: IBD candidates from the reactor **on** period formed by using **shifted** windows, therefore *accidental background for reactor on*. 

* Reactor Off Shifted ```IBD_off_shifted.npy```: IBD candidates from the reactor **off** period formed by using **shifted** windows, therefore *accidental background for reactor off*. 

*NB: multiple shifted windows are used to increase the size of the sample, so the absolute rate does not corresponds to the reactor on (non-shifted) sample. To scale back to the non-shifted, multiply rates by a factor of 0.194.*

*NB: the reactor off runs are 12.2x longer in duration than reactor on.*

Certain preselections were performed to form these datasets (and reduce the background already by about a factor of ten). This includes: 0 < delta_t (us) < 400, prompt_energy > 1 MeV, 0 <= delta_r <= 5. This selection can be shown to be over 95% efficient, and for this exercise should be considered fully efficient. 

All these datasets have the same format if loaded using the provided functions. Each dataset is a set of IBD candidates, stored as a 2D numpy array. Although this format is not very general (e.g. compared to having a class for each IBD candidate), it is very convenient for our purposes and numpy arrays computationally perform quickly. This [snippet](https://bitbucket.org/snippets/dan_saunders/aaggK) also gives an example of loading the simulation dataset, and how the array can be manipulated.

## Repository

Participants should clone this repository and look at the scripts included in this repository, under the directory ```exercises/IBD/```. Specifically, the script ```IBD.py``` can be used as a starting point for analysis. The other scripts may (or may not) be used in the reminder of the exercise, and introduced as needed.

# Part 1 - Cut based studies

This part of the exercise will give a feeling for the shapes of the different datasets, estimate the rates of each background component, and demonstrate the segmentation of the detector can be used to combat these backgrounds when using simple cuts. We begin by looking at the time difference between the prompt and delayed events for all IBD candidates: delta_t.

**a)** delta_t is an especially useful quantity. The shape of the delta_t distribution well demonstrates the contributions to the backgrounds in the analysis, since the correlated background and accidental background behave differently (by definition). Assuming no other selections are yet applied, start by sketching a predicted shape for the distribution, marking the contributions from the two accidental backgrounds, the correlated background, and any signal, for the region - 400 < delta_t (us) < 400. 

Make a note of the number of entries available in each dataset.

***

**b)** Plot the distribution of delta_t for the reactor off dataset, and compare with your sketch. 

*Hint - the following file gives a wealth of useful functions for plotting HEP style plots in Matplotlib*: [Plotting with Matplotlib](https://bitbucket.org/solidexperiment/starterkit/raw/master/Exercises/IBD/mpl_examples.py?at=master&fileviewer=file-view-default). This should be used in one of two ways: imported and the functions used directly (ok for the beginning of the exercise, but not for the entirety), or examples copied and edited as required. For this question, the function ```plot_histogram``` can be used. The matplotlib documentation is also excellent.

*Hint - you can use latex in matplotlib text objects, using the same font as default, by doing*: ```$\mathregular{\Delta t}$```

Once you are content with your plot, compare it with the example [here](del_example).

***

**c)** Compare this plot with your sketch. There are two distinct contributions to the plot - identify them and associate them with the backgrounds. How would this plot look like with signal? You may notice the negative side of the plot is empty, in contrast to versions of this plot shown in the talks and at collaboration meetings - why is this? Under what circumstances could this be filled, and what would the shape look like?

***

**d)** What would the general trend of the signal to noise be as a function of delta_t (i.e. increasing or decreasing)? The default cut placed on delta_t (and indeed, the same logic used for most cuts) is to retain 90% of the signal, whilst maximising the overall signal to noise ratio. To two significant figures, what is the value of this cut?

*Hint - the histogram function included in the plotting has a cumulative tag (inc. normalisation), if you find that useful.*

***

**e) i)** Using the reactor on dataset, count the number of IBD candidates in this range of delta_t. 

**e) ii)** Given the expected number of IBD candidates for this period and given these selections is 15 (accurate to about 10%, but this error isn't needed), what is the expected signal to noise ratio (accurate to 2sf)?

**e) iii)** By using the shifted windows and the scale provided above (i.e. 0.194) to relate the shifted files to non-shifted files, or by any other means, measure the rate of B_cor and B_{acc, on} (provide statistical errors). 

*Note: the reactor off run is 12.2 times longer in duration than the reactor on run*

*Optional extension (time permitting): given the time constant of the correlated background is 93us being well approximated as an exponential, and given the accidental background can be well approximated as flat, add curves to describe the background.*

***

**f)** These backgrounds rates are a bit pitiful, but fortunately, our detector gives a lot more information than just delta_t. Repeat the above procedure to find a selection in delta_r. When plotting the cumulative distribution, use a fine binning (<0.1 cube sides). You'll notice the distribution is discrete at irregular intervals - why is this? Plot also B_{acc, on}. 

*Hint - the function ```plot_histograms``` in the plotting examples can utilised. Look at the code to understand what its doing, and either use it directly or copy parts for your own needs.*

Note: you may notice the plot looks abit different compared to previous times its been shown, e.g. separation isn't as good, and the accidental background shape is not so steep. It turns out this is due to the preselections used above, so not to worry. 
***

**g)** The following parts of the exercise will require considering the subset of IBD candidates that pass these conditions in delta_t and delta_r. To do this, look at the ```subselect_cut``` function. This returns an array that whose entries are that of the input array if they pass the condition. As the function is currently written, it applies an upper cut on a particular column. Write a new function called ```apply_rt_cuts``` that uses this function to apply the delta_t and delta_r selections to an input loaded array.

***

**h)** Use your function to remeasure the signal to noise (again, 2sf is fine). You should notice a significant increase in the ratio, demonstrating the benefits of segmentation!

***

**i)** Critical to the main analysis outcomes of SoLid is measurement of the anti neutrino spectrum, which for SoLid, means measuring the prompt energy spectrum. Since the signal is typically at a higher energy than the background, prompt energy can also be used to separate (e.g. by fitting for different contributions) the signal and background. Plot a stacked histogram of B_{Acc, Reactor}, B_{Acc, Environmental} and B_cor, to find a prediction of the background neutrino spectrum. Superpose the reactor on data for comparison (recall the reactor off run is 12.2 times longer in duration than the reactor on run).

*Note: Matplotlib does have some very nice functions for plotting stacked histograms. However, since we have to manipulate the distributions once they're binned, these functions cannot be used so readily. Alternatively, we'll histogram separately using numpy, and plot as a bar graph (see the function ```plot_bar_stack``` in the plotting script). The following code (which should be copied) shows how to begin making the plot using numpy (np) for histograming*:

```
#!python

data_on_nonshifted = apply_rt_cuts(data_getters.get_data('IBD_on_nonshifted.npy'))
data_on_shifted = apply_rt_cuts(data_getters.get_data('IBD_on_shifted.npy'))

# Histogram them all using the same range and number of bins. 
bins_on_shifted, bin_edges = np.histogram(data_on_shifted.T[-1], range = [1, 10], bins = 50)
bins_off_shifted, bin_edges = np.histogram(data_off_shifted.T[-1], range = [1, 10], bins = 50)

legend_labels = ['$\mathregular{B_{On, Reactor}}$', '$\mathregular{B_{On, Environmental}}$']
all_bin_heights = [0.18*bins_on_shifted - 0.18*0.082*bins_off_shifted, 0.18*0.082*bins_off_shifted]
        
ax = mpl_examples.plot_bar_stack(all_bin_heights, bin_edges, [0, 10], 'Prompt Energy (MeV)', 'N', legend_labels)
```

Make sure you understand what the plotting function is doing. The returns of np.histogram are numpy histograms, and these can be added or scaled just like numbers. Also, notice how the return of mpl_examples.plot_bar_stack is the plot itself, which can still be used. To superpose the data, try the errorbar function:

```
#!python

ax.errorbar(xs, ys, yerr = None)
```

You should find the data agrees fairly well with the background expectation. Is there a neutrino signal? If there is, how strong is the signal? If not, is it a problem that no neutrino signal was observed? 

***
***

# Part 2 - Multivariate techniques

The previous part of the exercise applied orthogonal cuts in two IBD variables. Whereas this can reduce the background, with fewer systematic errors, the background reduction can be reduced by a significant factor by using multivariate (or machine learning) techniques. For training purposes, we will only use these two variables, which are already familiar. 

**j)** Lets revisit the distributions of delta_t and delta_r, now in 2D, and for the **full range available**. Sketch a scatter plot of the expectation of delta_t vs delta_r for signal, accidental background and correlated background. Use the ```scatter_plot``` function to make the plot for signal and reactor off background, and also mark the cuts that were used in the previous section. Is it possible to make a scatter plot that shows all sources of background?

*Hint - the plots may get crowded if showing the full datasets. Try a subset, like the first 1k entries. 2D histograms could also be used, although we want to look at specific events for training below.*

*Hint - the functions ax.hline(y) and ax.vline(x) provide easy ways to add straight lines to plots.*

You can check your plot with the solution [here](scatter_example).

***

*This remainder of the exercise uses machine learning techniques. If you are completely unfamiliar with these, the exercises will not be the best introduction to this topic. On the other hand, if you are aware of the techniques and want to see a short example of how to do this in python, this is ideal*.

**k)** The scatter plots from above demonstrate that the IBD signal shapes are more complex than straight lines, demonstrating cuts are not the most optimal way to make decisions for signal and background. It can be shown mathematically that the best way to make such a decision is to sample the likelihood function. In the case of 2D, finding that function can be done accurately, but this becomes challenging in higher number of dimensions. 

Machine learning techniques *approximate* the likelihood function given relatively small datasets, and this process is known as *training*. There are many different machine learning techniques. In summary, they each approximate different shapes better, so some techniques are best for some problems, whereas some other techniques are better for others. They also vary on the amount of tuning required by the user.

We will look at using an SVM classifier. These are very powerful, especially for small datasets, and require very little tuning to get decent results. However, they are computationally expensive, and often don't provide the optimum discrimination (e.g. compared to BDTs or convolutional neutral nets). 

**k) i)** We will train an SVM classifier using signal and reactor off data. How effective would one expect the classifier to tackle B_on?

**k) ii)** Load the required datasets, and split them into a training dataset and a separate test dataset. Remember to only extract the specific columns for training (i.e. 0 and 3). What are the advantages of using a test dataset instead of the training dataset for evaluating the performance of the classifier? 

*Hint - the training set will be optimum after around 2k entries for the training datasets. To retrieve a subset of a numpy array, you can do something like ```data_subset = data[0:2000]```.*

**k) iii)** The two training datasets needs to be merged into a single array and another array used as a tag for the classifier. The ordering of the merged array and the tags needs to be respected. 

*Hint - two numpy arrays can be merged (one after the other) like: ```z = np.concatenate((x, y)) ```*

*Hint - a 1D array of n entries for all ones can be made with ```np.ones(n)``` and zeros made with ```np.zeros(n)```.*

**k) iv)** Annoyingly, SVMs are scale dependent, and all variables need to be scaled to be O(10). There is a useful *scaler* object in scikit learn to do this for us, which can then be recycled for use later. It can be used like this:

```
#!python

scaler = preprocessing.StandardScaler().fit(data_train)
data_train_scaled = scaler.transform(data_train)
```

**k) v)** Create an SVM classifier and train on the training data set. The probability flag is required so the classifier can later return probability values for specific events. The training should only take a few seconds.

```
#!python

clf = svm.SVC(probability=True)
clf.fit(data_train_scaled, tags)
```

***
