from __future__ import print_function
from os import path
from pathlib import Path
from random import seed, random
from re import VERBOSE, IGNORECASE, compile
from sys import stdout
import shutil
import glob
import os

import numpy
import matplotlib
from matplotlib import pyplot as plt

import bumps.dream.state
from bumps.cli import save_best
from bumps.mapper import MPMapper
from bumps.fitters import FitDriver, DreamFit, MPFit
from bumps.fitproblem import load_problem

from . import api_base

# CRUFT: bumps 1.0 changed problem.models from Iter[FitProblem] to Iter[Fitness]
def iter_chisq(problem):
    """
    Iterate over chisq for each model.

    Old bumps shimmered between FitProblem and MultiFitProblem, with
    MultiFitProblem.models returning a sequence of FitProblem. New bumps
    has only FitProblem with FitProblem.models returning a sequence of Fitness.
    """
    try:
        from bumps.fitproblem import fitness_chisq
    except ImportError:
        def fitness_chisq(M):
            raise NotImplementedError("chisq_iter is confused")
    models_iter = getattr(problem, 'models', [problem])
    for M in models_iter:
        if hasattr(M, 'chisq'):
            yield M.chisq()
        else:
            yield fitness_chisq(M)


def iter_models(problem):
    """
    Iterate over fitness for each model.

    Old bumps shimmered between FitProblem and MultiFitProblem, with
    MultiFitProblem.models returning a sequence of FitProblem. New bumps
    has only FitProblem with FitProblem.models returning a sequence of Fitness.
    """
    _sentinel = object()
    attr = getattr(problem, 'models', _sentinel)
    if attr is _sentinel:
        models_iter = [problem.fitness]  # may raise, but only if needed
    else:
        models_iter = attr

    for M in models_iter:
        if hasattr(M, 'chisq'):  # iterating over FitProblem
            # TODO: By calling .chisq() I currently force an update of the cost function. There must be a better way
            # The model iterator should be triggering Fitness.model_update()
            M.chisq()
            M = M.fitness
        yield M


class CBumpsAPI(api_base.CBaseAPI):
    def __init__(self, spath=".", mcmcpath=".", runfile="", state=None, problem=None, load_state=True):
        super().__init__(spath, mcmcpath, runfile)
        self.problem = self.fnRestoreFitProblem() if problem is None else problem
        if load_state:
            self.state = self.fnRestoreState() if state is None else state

        self.cov=None
        self.stderr=None

    def fnBackup(self, origin=None, target=None):
        if origin is None:
            origin = Path(self.spath).expanduser().resolve()
        else:
            origin = Path(origin).expanduser().resolve()
        if target is None:
            target = (Path(self.spath).expanduser().resolve()) / 'rsbackup'
        else:
            target = Path(target).expanduser().resolve()

        target.mkdir(parents=True, exist_ok=True)

        for pattern in ('*.dat', '*.py', '*.pyc'):
            for file in origin.glob(pattern):
                shutil.copy(file, target)

    def fnGetAllParameterNames(self, model: int = 0):
        """
        Returns all model parameter names of the problem, not just those for which fit ranges are defined
        :param model: the model number of the problem
        :return: (list) model parameter names
        """
        if self.problem is None:
            return []

        allpars = self.problem.model_parameters()['models'][model].keys()
        return allpars

    def fnLoadBest(self):
        """
        Loads best fit parameters from state into model
        :return: no return value
        """
        if self.state is not None and self.problem is not None:
            p = self.state.best()[0]
            self.problem.setp(p)

    def fnLoadMCMCResults(self):
        # load Parameter
        if self.diParameters == {}:
            self.diParameters, _ = self.fnLoadParameters()
        lParName = self.diParameters.keys()

        # parvars is a list of variables(parameters) to return for each point
        parvars = [i for i in range(len(lParName))]
        draw = self.state.draw(1, parvars, None)
        points = draw.points
        logp = draw.logp

        return points, lParName, logp

    def fnLoadMolgroups(self, problem=None):
        """Load molecular profiles and derived results for the current parameter vector.

        Prefer legacy exports attached to the problem. For modern MolgroupsExperiment
        models, export the first available molgroups layer (one contrast), including
        its base, additional and overlay groups. No statistical analysis is done here.
        """
        if problem is None:
            return None, None

        moldict = getattr(problem, 'moldat', None)
        diResults = getattr(problem, 'results', None)
        if moldict is None or diResults is None:
            layer = None
            for model in iter_models(problem):
                # Mixed experiments store the individual samples in their parts.
                for part in getattr(model, 'parts', [model]):
                    layer = getattr(getattr(part, 'sample', None), 'molgroups_layer', None)
                    if layer is not None:
                        break
                if layer is not None:
                    # Match the evaluation used by molgroups' results table, so
                    # molecular objects and reference points reflect current parameters.
                    model.update()
                    model.nllf()
                    break
            if layer is None:
                return None, None

            moldict, diResults = {}, {}
            for group in [layer.base_group] + layer.add_groups + layer.overlay_groups:
                zaxis = group._stored_profile['zaxis'].copy()
                moldict = group._molgroup.fnWriteGroup2Dict(moldict, group.name, zaxis)
                diResults = group._molgroup.fnWriteResults2Dict(diResults, group.name)
                diResults.setdefault(group.name, {}).update(group._stored_profile['referencepoints'])

        diMolgroups = {}

        for group in moldict:
            tdata = (moldict[group]['header']).split()  # read header that contains molgroup data
            diMolgroups[tdata[1]] = {}
            diMolgroups[tdata[1]].update({'headerdata': {}})
            diMolgroups[tdata[1]]['headerdata'].update({'Type': tdata[0]})
            diMolgroups[tdata[1]]['headerdata'].update({'ID': tdata[1]})
            for j in range(2, len(tdata), 2):
                diMolgroups[tdata[1]]['headerdata'].update({tdata[j]: tdata[j + 1]})

            zax = moldict[group]['zaxis']
            areaax = moldict[group]['area']
            nslax = moldict[group]['sl']
            sldax = moldict[group]['sld']
            diMolgroups[tdata[1]].update({'zaxis': zax, 'area': areaax, 'sl': nslax, 'sld': sldax})

        return diMolgroups, diResults

    # LoadStatResults returns a list of variable names, a logP array, and a numpy.ndarray
    # [values,var_numbers].
    def fnLoadParameters(self):
        if self.state is None:
            self.state = self.fnRestoreState()

        if self.state is not None:
            p = self.state.best()[0]
            self.problem.setp(p)
        else:
            p = self.problem.getp()
            print('Parameter directory does not contain best fit because state not loaded.')
            print('Parameter values are from initialization of the model.')

        # from bumps.cli import load_best
        # load_best(problem, os.path.join(self.mcmcpath, self.runfile) + '.par')

        # In bumps 1.0.4 the following could be written as:
        #average_chisq = numpy.mean([fitness_chisq(M) for M in self.problem.models])
        average_chisq = numpy.mean(list(iter_chisq(self.problem)))
        pnamekeys = self.problem.labels()

        # Do not accept parameter names with spaces, replace with underscore
        for i in range(len(pnamekeys)):
            pnamekeys[i] = pnamekeys[i].replace(" ", "_")

        for element in pnamekeys:
            self.diParameters[element] = {}
        bounds = self.problem.bounds()

        for key in pnamekeys:
            parindex = pnamekeys.index(key)
            self.diParameters[key]["number"] = parindex
            self.diParameters[key]["lowerlimit"] = float(bounds[0][parindex])
            self.diParameters[key]["upperlimit"] = float(bounds[1][parindex])
            self.diParameters[key]["value"] = float(p[parindex])
            self.diParameters[key]["relval"] = (
                self.diParameters[key]["value"] - self.diParameters[key]["lowerlimit"]
            ) / (
                self.diParameters[key]["upperlimit"]
                - self.diParameters[key]["lowerlimit"]
            )
            # TODO: Do we still need this? Set to dummy value
            self.diParameters[key]["variable"] = key
            # TODO: Do we still need this? Would have to figure out how to get the confidence limits from state
            self.diParameters[key]["error"] = 0.01

        return self.diParameters, average_chisq

    def fnLoadStatData(self, dSparse=0, rescale_small_numbers=True, skip_entries=None):
        if skip_entries is None:
            skip_entries = []

        if path.isfile(os.path.join(self.spath, self.mcmcpath, "sErr.dat")) or \
                path.isfile(os.path.join(self.spath, self.mcmcpath, "isErr.dat")):
            diStatRawData = self.fnLoadsErr()
        else:
            points, lParName, logp = self.fnLoadMCMCResults()
            diStatRawData = {"Parameters": {}}
            diStatRawData["Parameters"]["Chisq"] = {}
            # TODO: Work on better chisq handling
            diStatRawData["Parameters"]["Chisq"]["Values"] = []
            for parname in lParName:
                diStatRawData["Parameters"][parname] = {}
                diStatRawData["Parameters"][parname]["Values"] = []

            seed()
            for j in range(len(points[:, 0])):
                if dSparse == 0 or (dSparse > 1 and j < dSparse) or (1 >= dSparse > random()):
                    diStatRawData["Parameters"]["Chisq"]["Values"].append(logp[j])
                    for i, parname in enumerate(lParName):
                        diStatRawData["Parameters"][parname]["Values"].append(points[j, i])

            self.fnSaveSingleColumnsFromStatDict(os.path.join(self.spath, self.mcmcpath, "sErr.dat"),
                                                 diStatRawData["Parameters"], skip_entries)

        return diStatRawData

    # deletes the backup directory after restoring it
    def fnRemoveBackup(self, origin=None, target=None):
        if origin is None:
            origin = self.spath
        if target is None:
            target = self.spath + '/rsbackup'
        if path.isdir(target):
            self.fnRestoreBackup(origin, target)
            shutil.rmtree(target)

    def fnReplaceParameterLimitsInSetup(self, sname, flowerlimit, fupperlimit, modify=None):
        """
        Scans self.runfile file for parameter with name sname and replaces the
        lower and upper fit limits by the given values If an initialization value is given as part of the Parameter()
        function, it will be replaced as well. The value= argument should follow the name= argument in Parameter()
        :param sname: name of the parameter
        :param flowerlimit: lower fit bound
        :param fupperlimit: upper fit bound
        :param modify: default is None, 'add' add parameter with name and limits, 'remove' remove parameter from script
        :return: None
        """

        file = open(os.path.join(self.spath, self.runfile) + '.py', 'r+')
        data = file.readlines()
        file.close()
        smatch = compile(r"(.*?Parameter.*?name=\'"+sname+r"[\"\'].+?=).+?(\).+?range\().+?(,).+?(\).*)",
                         IGNORECASE | VERBOSE)
        # version when .range() is present but no parameter value is provided
        smatch2 = compile(r"(.*?\."+sname+r'\.range\().+?(,).+?(\).*)', IGNORECASE | VERBOSE)
        newdata = []
        found_match = False
        for line in data:
            # apply version 1 for general case
            newline = smatch.sub(r'\1 ' + str(0.5*(flowerlimit+fupperlimit)) + r'\2 ' + str(flowerlimit) + r'\3 ' +
                                 str(fupperlimit) + r'\4', line)
            # apply version 2 to catch both cases, potentially redundant for limits
            newline = smatch2.sub(r'\1 ' + str(flowerlimit) + r'\2 ' + str(fupperlimit) + r'\3', newline)

            mstring1 = smatch.match(line)
            mstring2 = smatch2.match(line)
            if mstring1 or mstring2:
                found_match = True
                # check if instruction is commented out, but we want to add it to the script
                # does not support comment blocks
                if modify == 'add':
                    newline = newline.strip()
                    while len(newline) > 0 and newline[0] == '#':
                        newline = newline[1:]
                    newline = newline.strip()
                    newline = newline + '\n'
            # remove par if match found and flag set
            if not (modify == 'remove' and (mstring1 or mstring2)):
                newdata.append(newline)

        if modify == 'add' and not found_match:
            insertpoint = None
            codestr = ''
            smatch3 = compile(r".*?Experiment.*?model.*?=(.*?)\).*", IGNORECASE | VERBOSE)
            for i, line in reversed(list(enumerate(newdata))):
                mstring = smatch3.match(line)
                if mstring:
                    insertpoint = i
                    modelname = mstring.groups()[0]
                    modelname = modelname.strip()
                    codestr = modelname + '.' + sname + '.range(' + str(flowerlimit) + ', ' + str(fupperlimit) + ')\n'

            if insertpoint is not None and insertpoint > 0:
                if newdata[insertpoint-1].isspace():
                    insertpoint -= 1
                newdata.insert(insertpoint, codestr)

        file = open(os.path.join(self.spath, self.runfile) + '.py', 'w')
        file.writelines(newdata)
        file.close()

    # copies all files from the backup directory (target) to origin
    def fnRestoreBackup(self, origin=None, target=None):
        if origin is None:
            origin = self.spath
        if target is None:
            target = self.spath + '/rsbackup'
        if path.isdir(target):
            for file in glob.glob(target + r'/*.*'):
                shutil.copy(file, origin)

    def fnRestoreFit(self):
        self.problem = self.fnRestoreFitProblem()
        self.state = self.fnRestoreState()
        self.fnLoadBest()

    def fnRestoreFitProblem(self):
        if path.isfile(os.path.join(self.spath, self.runfile + ".py")):
            problem = load_problem(os.path.join(self.spath, self.runfile + ".py"))
        else:
            print("No file: " + os.path.join(self.spath, self.runfile + ".py"))
            print("No problem to reload.")
            problem = None
        return problem

    def fnRestoreState(self):
        fulldir = os.path.join(self.spath, self.mcmcpath)
        if path.isdir(fulldir) and self.problem is not None:
            filename = os.path.join(fulldir, self.runfile)
            print("Restoring state from " + str(filename))
            try:
                state = bumps.dream.state.load_state(filename)
                state.mark_outliers()  # ignore outlier chains
            except RuntimeError:
                print("No state in {}".format(fulldir))
                print("No state reloaded.")
                state = None
        elif self.problem is None:
            print("No problem loaded.")
            print("No state reloaded.")
            state = None
        else:
            print("No directory {}".format(fulldir))
            print("No state reloaded.")
            state = None
        return state

    def fnRestoreSmoothProfile(self, M):
        if hasattr(M, 'z') and hasattr(M, 'rho') and hasattr(M, 'irho'):
            return M.z, M.rho, M.irho
        elif hasattr(M, 'x') and hasattr(M, 'theory'):
            return M.x, M.theory(), numpy.zeros_like(M.x)
        else:
            return None, None, None

    def fnRunMCMC(self, burn:int=8000, steps:int=500, batch:bool=False, fitter:str='MCMC', reload_problem:bool=True,
                  resume:bool=False, alpha: float=0.01):
        """
        Runs fit for Bumps object.

        :param burn: number of burn steps of the MCMC
        :param steps: number of production steps of the MCMC or the LM
        :param batch: uses the bumps 'batch' option, which silences most output and plot generation
        :param fitter: Default is 'MCMC', but 'LM' is supported, as well.
        :param reload_problem: determines whether the problem is reloaded from disk or whether the internally stored
                               problem is used, including any potential best-fit parameters from a previous run or
                               restore.
        :param resume: if True, resumes a fit from the store directory
        :param alpha: Dream convergence criterion
        :return: no return value
        """

        # Calling bumps functions directl
        model_file = os.path.join(self.spath, self.runfile + '.py')
        mcmcpath = os.path.join(self.spath, self.mcmcpath)

        if not os.path.isdir(mcmcpath):
            os.mkdir(mcmcpath)

        # save model file in output directory, if such is used
        if os.path.isfile(model_file):
            shutil.copy(model_file, mcmcpath)

            if reload_problem or self.problem is None:
                self.problem = self.fnRestoreFitProblem()

        mapper = MPMapper.start_mapper(self.problem, None, cpus=0)
        monitors = None if not batch else []

        if fitter == 'MCMC':
            driver = FitDriver(fitclass=DreamFit, mapper=mapper, problem=self.problem, init='lhs', steps=steps,
                               burn=burn, monitors=monitors, xtol=1e-6, ftol=1e-8, alpha=alpha)
        elif fitter == 'LM':
            driver = FitDriver(fitclass=MPFit, mapper=mapper, problem=self.problem, monitors=monitors,
                               steps=steps, xtol=1e-6, ftol=1e-8)
        else:
            driver = None
        if resume:
            x, fx = driver.fit(resume=os.path.join(mcmcpath, self.runfile))
        else:
            x, fx = driver.fit()

        # save covariance matrix for LM fit
        if fitter == 'LM':
            self.cov = driver.cov()
            self.stderr = driver.stderr()

        # try to deal with matplotlib memory leaks
        matplotlib.interactive(False)

        # .err and .par files
        self.problem.output_path = os.path.join(mcmcpath, self.runfile)
        save_best(driver, self.problem, x)

        # try to deal with matplotlib cache issues by deleting the cache
        fig = plt.figure()
        # TODO: should this be fig.clear()?
        plt.figure().clear()
        plt.cla()
        plt.clf()
        plt.close("all")

        # Save the first (and only?) model
        M = next(iter_models(self.problem))
        M.save(os.path.join(mcmcpath, self.runfile))

        # .mcmc and .point files
        driver.save(os.path.join(mcmcpath, self.runfile))

        if not batch:
            # stat table and yet other files
            driver.show()
            # plots and other files
            driver.plot(os.path.join(mcmcpath, self.runfile))

    def fnSaveMolgroups(self, problem):
        # saves bilayer and protein information from a bumps / refl1d problem object into a mol.dat file
        # sequentially using the methods provided in molgroups
        fp = open(self.spath + '/mol.dat', "w")
        z = numpy.linspace(0, problem.dimension * problem.stepsize, problem.dimension, endpoint=False)
        try:
            problem.extra[0].fnWriteGroup2File(fp, 'bilayer', z)
            problem.extra[1].fnWriteGroup2File(fp, 'protein', z)
        except Exception:
            problem.extra.fnWriteGroup2File(fp, 'bilayer', z)
        fp.close()
        stdout.flush()

    def fnUpdateModelPars(self, diNewPars):
        liParameters = list(self.diParameters.keys())
        # sort by number of appereance in runfile
        liParameters = sorted(liParameters, key=lambda keyitem: self.diParameters[keyitem]['number'])
        for element in liParameters:
            if element not in list(diNewPars.keys()):
                print('Parameter ' + element + ' not specified.')
                # check failed -> exit method
                return
            # else:
                # print(element + ' ' + str(diNewPars[element]))

        p = [diNewPars[parameter] for parameter in liParameters]
        self.problem.setp(p)
        self.problem.model_update()


