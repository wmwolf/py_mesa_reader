import ast
import os
import re
from os.path import join
from pathlib import Path

import numpy as np
from pandas import read_csv


class ProfileError(Exception):
    def __init__(self, msg):
        super().__init__(self, msg)


class HistoryError(Exception):
    def __init__(self, msg):
        super().__init__(self, msg)


class ModelNumberError(Exception):
    def __init__(self, msg):
        super().__init__(self, msg)


class BadPathError(Exception):
    def __init__(self, msg):
        super().__init__(self, msg)


class UnknownFileTypeError(Exception):
    def __init__(self, msg):
        super().__init__(self, msg)


class MesaData:
    """Structure containing data from a Mesa output file.

    Reads a profile or history output file from mesa. Assumes a file with
    the following structure:

    - line 1: header names
    - line 2: header data
    - line 3: blank
    - line 4: main data names
    - line 5: main data values

    This structure can be altered by using the class methods
    MesaData.set_header_rows and MesaData.set_data_rows.

    Parameters
    ----------
    file_name : str, optional
        File name to be read in. Default is 'LOGS/history.data', which works
        for scripts in a standard work directory with a standard logs directory
        for accessing the history data.

    Attributes
    ----------
    file_name : str
        Path to file from which the data is read.
    bulk_data : numpy.ndarray
        The main data (line 6 and below) in record array format. Primarily
        accessed via the `data` method.
    bulk_names : tuple of str
        Tuple of all available data column names that are valid inputs for
        `data`. Essentially the column names in line 4 of `file_name`.
    header_data : dict
        Header data (line 2 of `file_name`) in dict format
    header_names : list of str
        List of all available header column names that are valid inputs for
        `header`. Essentially the column names in line 1 of `file_name`.
    """

    header_names_line = 2
    bulk_names_line = 6

    @classmethod
    def set_header_name_line(cls, name_line=2):
        cls.header_names_line = name_line

    @classmethod
    def set_data_rows(cls, name_line=6):
        cls.bulk_names_line = name_line

    # For pickle support
    def __getstate__(self):
        return (
            self.file_name,
            self.bulk_data,
            self.bulk_names,
            self.header_data,
            self.header_names,
        )

    # For pickle support
    def __setstate__(self, state):
        (
            self.file_name,
            self.bulk_data,
            self.bulk_names,
            self.header_data,
            self.header_names,
        ) = state

    def __init__(self, file_name=join(".", "LOGS", "history.data"), file_type=None):
        """Make a MesaData object from a Mesa output file.

        Reads a profile or history output file from mesa. Assumes a file with
        the following structure:

        line 1: header names
        line 2: header data
        line 3: blank
        line 4: main data names
        line 5: main data values

        This structure can be altered by using the class methods
        `MesaData.set_header_rows` and `MesaData.set_data_rows`.

        Parameters
        ----------
        file_name : str, optional
            File name to be read in. Default is 'LOGS/history.data'

        file_type : str, optional
            File type of file to be read.  Default is None, which will
            auto-detect the type based on file extension.  Valid values are
            'model' (a saved model) and 'log' (history or profile output).
        """
        self.file_name = file_name
        self.file_type = file_type
        self.bulk_data = None
        self.bulk_names = None
        self.header_data = None
        self.header_names = None
        self.read_data()

    def __lt__(self, other):
        try:
            sage = float(self.star_age)
            oage = float(other.star_age)
            return sage < oage
        except Exception:
            return self.file_name < other.file_name

    def __str__(self):
        try:
            model_number = int(self.model_number)
            age = float(self.star_age)
            return "MESA model # {:6}, t = {:20.10g} yr".format(model_number, age)
        except Exception:
            return "{}".format(self.file_name)

    def read_data(self):
        """Decide if data file is log output or a model, then load the data

        Log files and models are structured differently, so different methods
        will be required to read in each. This method figures out which one
        should be called and then punts to that method.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        # attempt auto-detection of file_type (if not supplied)
        if self.file_type is None:
            if Path(self.file_name).suffix in [".data", ".log"]:
                self.file_type = "log"
            elif Path(self.file_name).suffix == ".mod":
                self.file_type = "model"
            else:
                raise UnknownFileTypeError(
                    "Unknown file type for file {}".format(self.file_name)
                )

        # punt to reading method appropriate for each file type
        if self.file_type == "model":
            self.read_model_data()
        elif self.file_type == "log":
            self.read_log_data()
        else:
            raise UnknownFileTypeError("Unknown file type {}".format(self.file_type))

    def read_log_data(self):
        """Reads in or update data from the original log (.data or .log) file.

        This re-reads the data from the originally-provided file name. Mostly
        useful if the data file has been changed since it was first read in or
        if the class methods MesaData.set_header_rows or MesaData.set_data_rows
        have been used to alter how the data have been read in.

        Returns
        -------
        None
        """
        # pandas.read_csv parses the bulk table in C, which is dramatically
        # faster than numpy.genfromtxt's line-by-line Python parsing for the
        # large history/profile files this package targets.
        with open(self.file_name, "r") as file:
            # Advance to and read the header name/value rows.
            for _ in range(MesaData.header_names_line - 1):
                file.readline()
            self.header_names = file.readline().split()
            header_data = [ast.literal_eval(datum) for datum in file.readline().split()]

            # Advance to the bulk-name row, which read_csv consumes as its
            # column header. The number of intervening lines is derived from
            # the (configurable) line positions rather than hard-coded.
            for _ in range(MesaData.bulk_names_line - MesaData.header_names_line - 2):
                file.readline()
            dataframe = read_csv(file, sep=r"\s+", dtype=None)
            records = dataframe.to_records(index=False)
            self.bulk_names = tuple(dataframe.columns)
            self.bulk_data = np.array(records, dtype=records.dtype.descr)

        self.header_data = dict(zip(self.header_names, header_data))
        self.remove_backups()

    def read_model_data(self):
        """Read in or update data from the original model (.mod) file.

        Models are assumed to have the following structure:

        - lines of comments and otherwise [considered] useless information
        - one or more blank line
        - Header information (names and values separated by one or more space, one per line)
        - one or more blank lines
        - ONE line of column names (strings separated by one or more spaces)
        - many lines of bulk data (integer followed by many doubles, separated by one or more spaces)
        - a blank line
        - everything else is ignored

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        def pythonize_number(num_string):
            """Convert fortran double [string] to python readable number [string].

            Converts numbers with exponential notation of D+, D-, d+, or d-
            to E+ or E- so that a python interpreter properly understands them.
            Also restores the exponent letter that Fortran drops when a
            three-digit exponent doesn't fit the field (e.g.
            ``9.9999999999999982-100`` becomes ``9.9999999999999982E-100``).
            Leaves all other strings untouched.
            """
            num_string = re.sub(r"(d|D)\+", "E+", num_string)
            num_string = re.sub(r"(d|D)-", "E-", num_string)
            return re.sub(r"^([+-]?\d*\.\d*)([+-]\d+)$", r"\1E\2", num_string)

        with open(self.file_name, "r") as f:
            lines = f.readlines()
        # Walk through file until we get to the last blank line, saving
        # relevant data as we go.
        blank_line_matcher = re.compile(r"^\s*$")
        i = 0
        found_blank_line = False
        while not found_blank_line:
            i += 1
            found_blank_line = blank_line_matcher.match(lines[i]) is not None
        # now on blank line 1, advance through one or more lines to get to
        # header data
        while found_blank_line:
            i += 1
            found_blank_line = blank_line_matcher.match(lines[i]) is not None
        # now done with blank lines and on to header data
        self.header_names = []
        self.header_data = {}
        while not found_blank_line:
            name, val = [datum.strip() for datum in lines[i].split()[:2]]
            self.header_data[name] = ast.literal_eval(pythonize_number(val))
            self.header_names.append(name)
            i += 1
            found_blank_line = blank_line_matcher.match(lines[i]) is not None
        # now on blank line 2, advance until we get to column names
        while found_blank_line:
            i += 1
            found_blank_line = blank_line_matcher.match(lines[i]) is not None
        self.bulk_names = ["zone"]
        self.bulk_names += lines[i].split()
        i += 1
        self.bulk_data = {}
        temp_data = []
        found_blank_line = False
        while not found_blank_line:
            temp_data.append(
                [
                    ast.literal_eval(pythonize_number(datum))
                    for datum in lines[i].split()
                ]
            )
            i += 1
            found_blank_line = blank_line_matcher.match(lines[i]) is not None
        temp_data = np.array(temp_data).T
        for i in range(len(self.bulk_names)):
            self.bulk_data[self.bulk_names[i]] = temp_data[i]
            # self.bulk_data = np.array(temp_data, names=self.bulk_names)

    def data(self, key):
        """Accesses the data and returns a numpy array with the appropriate data

        Accepts a string key, like star_age (for history files) or logRho (for
        profile files) and returns the corresponding numpy array of data for
        that data type. Can also just use the shorthand methods that have the
        same name of the key.

        Parameters
        ----------
        key : str
            Name of data. Must match a main data title in the source file. If it
            is not a data title, will first check for a log_[`key`] or ln[`key`]
            version and return an exponentiated version of that data. If `key`
            looks like a `log_*` or `ln_*` name, searches for a linear
            quantity of the appropriate name and returns the expected
            logarithmic quantity.

        Returns
        -------
        numpy.ndarray
            Array of values for data corresponding to key at various time steps
            (history) or grid points (profile or model).

        Raises
        ------
        KeyError
            If `key` is an invalid key (i.e. not in `self.bulk_names` and no
            fallback logarithmic or linear quantities found)

        Examples
        --------
        You can either call `data` explicitly with `key` as an argument, or get
        the same result by calling it implicitly by treating `key` as an
        attribute.

        >>> m = MesaData()
        >>> x = m.data('star_age')
        >>> y = m.star_age
        >>> x == y
        True

        In this case, x and y are the same because the non-existent method
        MesaData.star_age will direct to to the corresponding MesaData.data
        call.

        Even data categories that are not in the file may still work.
        Specifically, if a linear quantity is available, but the log is asked
        for, the linear quantity will be first log-ified and then returned:

        >>> m = MesaData()
        >>> m.in_data('L')
        False
        >>> m.in_data('log_L')
        True
        >>> x = m.L
        >>> y = 10**m.log_L
        >>> x == y
        True

        Here, `data` was called implicitly with an argument of 'L' to get `x`.
        Since `'L'` was an invalid data category, it first looked to see if a
        logarithmic version existed. Indeed, `'log_L'` was present, so it was
        retrieved, exponentiated, and returned.
        """
        if self.in_data(key):
            return self.bulk_data[key]
        elif self._log_version(key) is not None:
            return 10 ** self.bulk_data[self._log_version(key)]
        elif self._ln_version(key) is not None:
            return np.exp(self.bulk_data[self._ln_version(key)])
        elif self._exp10_version(key) is not None:
            return np.log10(self.bulk_data[self._exp10_version(key)])
        elif self._exp_version(key) is not None:
            return np.log(self.bulk_data[self._exp_version(key)])
        else:
            raise KeyError("'" + str(key) + "' is not a valid data type.")

    def header(self, key):
        """Accesses the header, returning a scalar the appropriate data

        Accepts a string key, like version_number and returns the corresponding
        datum for that key. Can also just use the shorthand
        methods that have the same name of the key.

        Parameters
        ----------
        key : string
            Name of data. Must match a main data title in the source file.

        Returns
        -------
        int or str or float
            Returns whatever value is below the corresponding key in the header
            lines of the source file.

        Raises
        ------
        KeyError
            If `key` is an invalid key (i.e. not in `self.header_names`)

        Examples
        --------
        Can call `header` explicitly with `key` as argument or implicitly,
        treating `key` as an attribute.

        In this case, x and y are the same because the non-existent method
        MesaData.version_number will first see if it can call
        MesaData.data('version_number'). Then, realizing that this doesn't make
        sense, it will instead call MesaData.header('version_number')

        >>> m = MesaData()
        >>> x = m.data('version_number')
        >>> y = m.version_number
        >>> x == y
        True
        """

        if not self.in_header(key):
            raise KeyError("'" + str(key) + "' is not a valid header name.")
        return self.header_data[key]

    def is_history(self):
        """Determine if the source file is a history file

        Checks if 'model_number' is a valid key for self.data. If it is, return
        True. Otherwise return False. This is used in determining whether or not
        to cleanse the file of backups and restarts in the MesaData.read_data.

        Returns
        -------
        bool
            True if file is a history file, otherwise False
        """
        return "model_number" in self.bulk_names

    def in_header(self, key):
        """Determine if `key` is an available header data category.

        Checks if string `key` is a valid argument of MesaData.header. Returns
        True if it is, otherwise False

        Parameters
        ----------
        key : str
            Candidate string for accessing header data. This is what you want
            to be able to use as an argument of `MesaData.header`.

        Returns
        -------
        bool
            True if `key` is a valid input to MesaData.header, otherwise False.

        Notes
        -----
        This is automatically called by MesaData.header, so the average user
        shouldn't need to call it.
        """
        return key in self.header_names

    def in_data(self, key):
        """Determine if `key` is an available main data category.

        Checks if string `key` is a valid argument of MesaData.data. Returns
        True if it is, otherwise False

        Parameters
        ----------
        key : str
            Candidate string for accessing main data. This is what you want
            to be able to use as an argument of MesaData.data.

        Returns
        -------
        bool
            True if `key` is a valid input to MesaData.data, otherwise False.

        Notes
        -----
        This is automatically called by MesaData.data, so the average user
        shouldn't need to call it.
        """
        return key in self.bulk_names

    def _log_version(self, key):
        """Determine if the log of the desired value is available and return it.

        If a log_10 version of the value desired is found in the data columns,
        the "logified" name will be returned. Otherwise it will return `None`.

        Parameters
        ----------
        key : str
            Candidate string for accessing main data. This is what you want
            to be able to use as an argument of MesaData.data.

        Returns
        -------
        str or `None`
            The "logified" version of the key, if available. If unavailable,
            `None`.
        """
        log_prefixes = ["log_", "log", "lg_", "lg"]
        for prefix in log_prefixes:
            if self.in_data(prefix + key):
                return prefix + key

    def _ln_version(self, key):
        """Determine if the ln of the desired value is available and return it.

        If a log_e version of the value desired is found in the data columns,
        the "ln-ified" name will be returned. Otherwise it will return `None`.

        Parameters
        ----------
        key : str
            Candidate string for accessing main data. This is what you want
            to be able to use as an argument of MesaData.data.

        Returns
        -------
        str or `None`
            The "ln-ified" version of the key, if available. If unavailable,
            `None`.
        """
        log_prefixes = ["ln_", "ln"]
        for prefix in log_prefixes:
            if self.in_data(prefix + key):
                return prefix + key

    def _exp10_version(self, key):
        """Find if the non-log version of a value is available and return it

        If a non-log version of the value desired is found in the data columns,
        the linear name will be returned. Otherwise it will return `None`.

        Parameters
        ----------
        key : str
            Candidate string for accessing main data. This is what you want
            to be able to use as an argument of MesaData.data.

        Returns
        -------
        str or `None`
            The linear version of the key, if available. If unavailable, `None`.
        """
        log_matcher = re.compile(r"^lo?g_?(.+)")
        matches = log_matcher.match(key)
        if matches is not None:
            groups = matches.groups()
            if self.in_data(groups[0]):
                return groups[0]

    def _exp_version(self, key):
        """Find if the non-ln version of a value is available and return it

        If a non-ln version of the value desired is found in the data columns,
        the linear name will be returned. Otherwise it will return `None`.

        Parameters
        ----------
        key : str
            Candidate string for accessing main data. This is what you want
            to be able to use as an argument of MesaData.data.

        Returns
        -------
        str or `None`
            The linear version of the key, if available. If unavailable, `None`.
        """
        log_matcher = re.compile(r"^ln_?(.+)")
        matches = log_matcher.match(key)
        if matches is not None:
            groups = matches.groups()
            if self.in_data(groups[0]):
                return groups[0]

    def _any_version(self, key):
        """Determine if `key` can point to a valid data category

        Parameters
        ----------
        key : str
            Candidate string for accessing main data. This is what you want
            to be able to use as an argument of MesaData.data.

        Returns
        -------
        bool
            True if `key` can be mapped to a data type either directly or by
            exponentiating/taking logarithms of existing data types
        """
        return (
            self.in_data(key)
            or self._log_version(key)
            or self._ln_version(key)
            or self._exp_version(key)
            or self._exp10_version(key)
        )

    def data_at_model_number(self, key, m_num):
        """Return main data at a specific model number (for history files).

        Finds the index i where MesaData.data('model_number')[i] == m_num. Then
        returns MesaData.data(key)[i]. Essentially lets you use model numbers
        to index data.

        Parameters
        ----------
        key : str
            Name of data. Must match a main data title in the source file.

        m_num : int
            Model number where you want to sample the data

        Returns
        -------
        float or int
            Value of MesaData.data(`key`) at the same index where
            MesaData.data('model_number') == `m_num`

        See Also
        --------
        index_of_model_number : returns the index for sampling, not the value
        """
        return self.data(key)[self.index_of_model_number(m_num)]

    def index_of_model_number(self, m_num):
        """Return index where MesaData.data('model_number') is `m_num`.

        Returns the index i where MesaData.data('model_number')[i] == m_num.

        Parameters
        ----------
        m_num : int
            Model number where you want to sample data

        Returns
        -------
        int
            The index where MesaData.data('model_number') == `m_num`

        Raises
        ------
        HistoryError
            If trying to access a non-history file

        ModelNumberError
            If zero or more than one model numbers matching `m_num` are found.

        See Also
        --------
        data_at_model_number : returns the datum of a specific key a model no.
        """
        if not self.is_history():
            raise HistoryError(
                "Can't get data at model number " + "because this isn't a history file"
            )
        index = np.where(self.data("model_number") == m_num)[0]
        if len(index) > 1:
            raise ModelNumberError(
                "Found more than one entry where model "
                + "number is "
                + str(m_num)
                + " in "
                + self.file_name
                + ". Report this."
            )
        elif len(index) == 0:
            raise ModelNumberError(
                "Couldn't find any entries with model " + "number " + str(m_num) + "."
            )
        elif len(index) == 1:
            return index[0]

    def remove_backups(self, dbg=False):
        """Cleanses a history file of backups and restarts

        If the file is a history file, goes through and ensure that the
        model_number data are monotonically increasing. It removes rows of data
        from all categories if there are earlier ones later in the file.

        Parameters
        ----------
        dbg : bool, optional
            If True, will output how many lines are cleansed. Default is False

        Returns
        -------
        None
        """
        if not self.is_history():
            return None
        if dbg:
            print("Scrubbing history...")

        # A row is genuine only if its model number is smaller than every model
        # number that comes after it; otherwise it is cruft superseded by a
        # later restart. `suffix_min[i]` is the minimum model number over rows
        # i..end, so `suffix_min[i + 1]` is the smallest future model number.
        # This is the vectorized (O(n)) form of the original per-row np.min
        # scan. Note that drop_duplicates(keep="last") is NOT equivalent: it
        # leaves the now-orphaned rows between a restart and its original run,
        # breaking the monotonicity of model_number.
        model_number = self.data("model_number")
        suffix_min = np.minimum.accumulate(model_number[::-1])[::-1]
        keep = np.ones(len(model_number), dtype=bool)
        keep[:-1] = model_number[:-1] < suffix_min[1:]

        n_removed = np.count_nonzero(~keep)
        if n_removed == 0:
            if dbg:
                print("Already clean!")
            return None
        if dbg:
            print("Removing {} lines.".format(n_removed))
        self.bulk_data = self.bulk_data[keep]

    def __getattr__(self, method_name):
        if self._any_version(method_name):
            return self.data(method_name)
        elif self.in_header(method_name):
            return self.header(method_name)
        else:
            raise AttributeError(method_name)


class MesaProfileIndex:
    """Structure containing data from the profile index from MESA output.

    Reads in data from profile index file from MESA, allowing a mapping from
    profile number to model number and vice versa. Mostly accessed via the
    MesaLogDir class.

    Parameters
    ----------
    file_name : str, optional
        Path to the profile index file to be read in. Default is
        'LOGS/profiles.index', which should work when the working directory is
        a standard work directory and the logs directory is of the default
        name.

    Attributes
    ----------
    file_name : str
        path to the profile index file
    index_data : dict
        dictionary containing all index data in numpy arrays.
    model_number_string : str
        header name of the model number column in `file_name`
    profile_number_string : str
        header name of the profile number column in `file_name`
    profile_numbers : numpy.ndarray
        List of all available profile numbers in order of their corresponding
        model numbers (i.e. time-order).
    model_numbers : numpy.ndarray
        Sorted list of all available model numbers.
    """

    index_start_line = 2
    index_end = None
    index_names = ["model_numbers", "priorities", "profile_numbers"]

    @classmethod
    def set_index_rows(cls, index_start=2, index_end=None):
        cls.index_start_line = index_start
        cls.index_end_line = index_end
        return index_start, index_end

    @classmethod
    def set_index_names(cls, name_arr):
        cls.index_names = name_arr
        return name_arr

    def __init__(self, file_name=join(".", "LOGS", "profiles.index")):
        self.file_name = file_name
        self.index_data = None
        self.model_number_string = ""
        self.profile_number_string = ""
        self.profile_numbers = None
        self.model_numbers = None
        self.read_index()

    def read_index(self):
        """Read (or re-read) data from `self.file_name`.

        Reads the index file into per-column numpy arrays, keyed by
        `MesaProfileIndex.index_names`, sorted in order of increasing model
        number, and establishes the `profile_numbers` and `model_numbers`
        attributes. Called automatically at instantiation, but may be called
        again to refresh data.

        Returns
        -------
        None
        """
        self.model_number_string = MesaProfileIndex.index_names[0]
        self.profile_number_string = MesaProfileIndex.index_names[-1]
        index_frame = read_csv(
            self.file_name,
            skiprows=MesaProfileIndex.index_start_line - 1,
            sep=r"\s+",
            header=None,
        )
        # Column 0 is the model number; sort rows by it so the index is in
        # time order regardless of how the file was written or edited.
        index_frame = index_frame.sort_values(by=0, kind="stable")
        self.index_data = {
            name: index_frame[column].to_numpy()
            for column, name in enumerate(MesaProfileIndex.index_names)
        }
        self.profile_numbers = self.data(self.profile_number_string)
        self.model_numbers = self.data(self.model_number_string)

    def data(self, key):
        """Access index data and return array of column corresponding to `key`.

        Parameters
        ----------
        key : str
            Name of column to be returned. Likely choices are 'model_numbers',
            'profile_numbers', or 'priorities'.

        Returns
        -------
        numpy.ndarray
            Array containing the data requested.

        Raises
        ------
        KeyError
            If input key is not a valid column header name.
        """
        if key not in self.index_names:
            raise KeyError("'" + str(key) + "' is not a column in " + self.file_name)
        return np.array(self.index_data[key])

    def have_profile_with_model_number(self, model_number):
        """Determines if given `model_number` has a matching profile number.

        Attributes
        ----------
        model_number : int
            model number to be checked for available profile number

        Returns
        -------
        bool
            True if `model_number` has a corresponding profile number. False
            otherwise.
        """
        return model_number in self.data(self.model_number_string)

    def have_profile_with_profile_number(self, profile_number):
        """Determines if given `profile_number` is a valid profile number.

        Attributes
        ----------
        profile_number : int
            profile number to be verified

        Returns
        -------
        bool
            True if `profile_number` has a corresponding entry in the index.
            False otherwise.
        """
        return profile_number in self.data(self.profile_number_string)

    def profile_with_model_number(self, model_number):
        """Converts a model number to a profile number if possible.

        If `model_number` has a corresponding profile number in the index,
        returns it. Otherwise throws an error.

        Attributes
        ----------
        model_number : int
            model number to be converted into a profile number

        Returns
        -------
        int
            profile number corresponding to `model_number`

        Raises
        ------
        ProfileError
            If no profile number can be found that corresponds to
            `model_number`
        """
        if not (self.have_profile_with_model_number(model_number)):
            raise ProfileError(
                "No profile with model number " + str(model_number) + "."
            )
        indices = np.where(self.data(self.model_number_string) == model_number)
        return np.take(self.data(self.profile_number_string), indices[0])[0]

    def model_with_profile_number(self, profile_number):
        """Converts a profile number to a profile number if possible.

        If `profile_number` has a corresponding model number in the index,
        returns it. Otherwise throws an error.

        Attributes
        ----------
        profile_number : int
            profile number to be converted into a model number

        Returns
        -------
        int
            model number corresponding to `profile_number`

        Raises
        ------
        ProfileError
            If no model number can be found that corresponds to
            `profile_number`
        """
        if not (self.have_profile_with_profile_number(profile_number)):
            raise ProfileError(
                "No Profile with profile number " + str(profile_number) + "."
            )
        indices = np.where(self.data(self.profile_number_string) == profile_number)
        return np.take(self.data(self.model_number_string), indices[0])[0]

    def __getattr__(self, method_name):
        if method_name in self.index_data.keys():
            return self.data(method_name)
        else:
            raise AttributeError(method_name)


class MesaLogDir:
    """Structure providing access to both history and profile output from MESA

    Provides access for accessing the history and profile data of a MESA run
    by linking profiles to the history through model numbers.

    Parameters
    ----------
    log_path : str, optional
        Path to the logs directory, default is 'LOGS'
    profile_prefix : str, optional
        Prefix before profile number in profile file names, default is
        'profile'
    profile_suffix : str, optional
        Suffix after profile number and period for profile file names, default
        is 'data'
    history_file : str, optional
        Name of the history file in the logs directory, default is
        'history.data'
    index_file : str, optional
        Name of the profiles index file in the logs directory, default is
        'profiles.index'
    memoize_profiles : bool, optional
        Determines whether or not profiles will be "memo-ized", default is
        True. If memoized, once a profile is called into existence, it is saved
        so that it need not be read in again. Good for quick, clean, repeated
        access of a profile, but bad for reading in many profiles for one-time
        uses as it will hog memory.

    Attributes
    -----------
    log_path : str
        Path to the logs directory; used (re-)reading data in
    profile_prefix : str
        Prefix before profile number in profile file names
    profile_suffix : str
        Suffix after profile number and period for profile file names
    history_file : str
        Base name (not path) of the history file in the logs directory
    index_file : str
        Base name (not path) of the profiles index file in the logs directory
    memoize_profiles : bool
        Determines whether or not profiles will be "memo-ized". Setting this
        after initialization will not delete profiles from memory. It will
        simply start/stop memoizing them. To clear out memoized profiles,
        re-read the data with `self.read_logs()`
    history_path : str
        Path to the history data file
    index_path : str
        Path to the profile index file
    history : mesa_reader.MesaData
        MesaData object containing history information from `self.history_path`
    history_data : mesa_reader.MesaData
        Alias for `self.history`
    profiles : mesa_reader.MesaProfileIndex
        MesaProfileIndex from profiles in `self.index_path`
    profile_numbers : numpy.ndarray
        Result of calling `self.profiles.profile_numbers`. Just the profile
        numbers of the simulation in order of corresponding model numbers.
    model_numbers : numpy.ndarray
        Result of calling `self.profiles.model_numbers`. Just the model numbers
        of the simulations that have corresponding profiles in ascending order.
    profile_dict : dict
        Stores MesaData objects from profiles. Keys to this dictionary are
        profile numbers, so presumably `self.profile_dict(5)` would yield the
        MesaData object obtained from the file `profile5.data` (assuming
        reasonable defaults) if such a profile was ever accessed. Will remain
        empty if memoization is shut off.
    """

    def __init__(
        self,
        log_path="LOGS",
        profile_prefix="profile",
        profile_suffix="data",
        history_file="history.data",
        index_file="profiles.index",
        memoize_profiles=True,
    ):
        self.log_path = log_path
        self.profile_prefix = profile_prefix
        self.profile_suffix = profile_suffix
        self.history_file = history_file
        self.index_file = index_file

        # Check if log_path and files are dir/files.
        if not os.path.isdir(self.log_path):
            raise BadPathError(self.log_path + " is not a valid directory.")

        self.history_path = os.path.join(self.log_path, self.history_file)
        if not os.path.isfile(self.history_path):
            raise BadPathError(
                self.history_file + " not found in " + self.log_path + "."
            )

        self.index_path = os.path.join(self.log_path, self.index_file)
        if not os.path.isfile(self.index_path):
            raise BadPathError(self.index_file + " not found in " + self.log_path + ".")

        self.memoize_profiles = memoize_profiles

        self.history = None
        self.history_data = None
        self.profiles = None
        self.profile_numbers = None
        self.model_numbers = None
        self.profile_dict = None
        self.read_logs()

    def read_logs(self):
        """Read (or re-read) data from the history and profile index.

        Reads in `self.history_path` and `self.index_file` for use in getting
        history data and profile information. This is automatically called at
        instantiation, but can be recalled by the user if for some reason the
        data needs to be refreshed (for instance, after changing some of the
        reader methods to read in specially-formatted output.)

        Returns
        -------
        None

        Note
        ----
        This, if called after initialization, will empty `self.profile_dict`,
        erasing all memo-ized profiles.
        """

        self.history = MesaData(self.history_path)
        self.history_data = self.history
        self.profiles = MesaProfileIndex(self.index_path)
        self.profile_numbers = self.profiles.profile_numbers
        self.model_numbers = self.profiles.model_numbers
        self.profile_dict = dict()

    def have_profile_with_model_number(self, m_num):
        """Checks to see if a model number has a corresponding profile number.

        Parameters
        ----------
        m_num : int
            model number to be checked

        Returns
        -------
        bool
            True if the model number is in `self.model_numbers`, otherwise
            False.
        """
        return self.profiles.have_profile_with_model_number(m_num)

    def have_profile_with_profile_number(self, p_num):
        """Checks to see if a given number is a valid profile number.

        Parameters
        ----------
        p_num : int
            profile number to be checked

        Returns
        -------
        bool
            True if profile number is in `self.profile_numbers`, otherwise
            False.
        """
        return self.profiles.have_profile_with_profile_number(p_num)

    def profile_with_model_number(self, m_num):
        """Converts a model number to a corresponding profile number

        Parameters
        ----------
        m_num : int
            model number to be converted

        Returns
        -------
        int
            profile number that corresponds to `m_num`.
        """
        return self.profiles.profile_with_model_number(m_num)

    def model_with_profile_number(self, p_num):
        """Converts a profile number to a corresponding model number

        Parameters
        ----------
        p_num : int
            profile number to be converted

        Returns
        -------
        int
            model number that corresponds to `p_num`.
        """
        return self.profiles.model_with_profile_number(p_num)

    def profile_data(self, model_number=-1, profile_number=-1):
        """Generate or retrieve MesaData from a model or profile number.

        If both a model number and a profile number is given, the model number
        takes precedence. If neither are given, the default is to return a
        MesaData object of the last profile (biggest model number). In either
        case, this generates (if it doesn't already exist) or retrieves (if it
        has already been generated and memoized) a MesaData object from the
        corresponding profile data.

        Parameters
        ----------
        model_number : int, optional
            model number for the profile MesaData object desired. Default is
            -1, corresponding to the last model number.
        profile_number : int, optional
            profile number for the profile MesaData object desired. Default is
            -1, corresponding to the last model number. If both `model_number`
            and `profile_number` are given, `profile_number` is ignored.

        Returns
        -------
        mesa_reader.MesaData
            Data for profile with desired model/profile number.
        """
        if model_number == -1:
            if profile_number == -1:
                to_use = self.profile_numbers[-1]
            else:
                to_use = profile_number
        else:
            to_use = self.profile_with_model_number(model_number)

        if to_use in self.profile_dict:
            return self.profile_dict[to_use]

        file_name = join(
            self.log_path,
            (self.profile_prefix + str(to_use) + "." + self.profile_suffix),
        )
        p = MesaData(file_name)
        if self.memoize_profiles:
            self.profile_dict[to_use] = p
        return p

    def select_models(self, f, *keys):
        """Yields model numbers for profiles that satisfy a given criteria.

        Given a function `f` of various time-domain (history) variables,
        `*keys` (i.e., categories in `self.history.bulk_names`), filters
        `self.model_numbers` and returns all model numbers that satisfy the
        criteria.

        Parameters
        ----------
        f : function
            A function of the same number of parameters as strings given for
            `keys` that returns a boolean. Should evaluate to `True` when
            condition is met and `False` otherwise.
        keys : str
            Name of data categories from `self.history.bulk_names` whose values
            are to be used in the arguments to `f`, in the same order that they
            appear as arguments in `f`.

        Returns
        -------
        numpy.ndarray
            Array of model numbers that have corresponding profiles where the
            condition given by `f` is `True`.

        Raises
        ------
        KeyError
            If any of the `keys` are invalid history keys.

        Examples
        --------
        >>> l = MesaLogDir()
        >>> def is_old_and_bright(age, log_lum):
        >>>     return age > 1e9 and log_lum > 3
        >>> m_nums = l.select_models(is_old_and_bright, 'star_age', 'log_L')

        Here, `m_nums` will contain all model numbers that have profiles where
        the age is greater than a billion years and the luminosity is greater
        than 1000 Lsun, provided that 'star_age' and 'log_L' are in
        `self.history.bulk_names`.
        """

        for key in keys:
            if not self.history.in_data(key):
                raise KeyError("'" + str(key) + "' is not a valid data type.")
        inputs = {}
        for m_num in self.model_numbers:
            this_input = []
            for key in keys:
                this_input.append(self.history.data_at_model_number(key, m_num))
            inputs[m_num] = this_input
        mask = np.array([f(*inputs[m_num]) for m_num in self.model_numbers])
        return self.model_numbers[mask]
